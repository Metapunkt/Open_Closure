"""Gate 83b — fair matched-accuracy trustability test on SciFact (verdict task).

Fixes the two confounds of the first SciFact run (Gate 83):
  1. Task is now a real DECISION (claim verdict: SUPPORT vs CONTRADICT) that both
     architectures learn from CONTENT -- not per-node role classification (which the
     bolt-on could not do and which handed the routed model the answer via its masks).
  2. The mask encodes EXTERNAL citation metadata only -- which cited document is the
     actual evidence doc vs the OTHER cited docs -- which does NOT reveal the verdict.
     So the routed model's accuracy is no longer confounded by being handed the label.

Stronger encoder (O13 'thin hybrid' form): a frozen TF-IDF + Truncated-SVD (LSA)
sentence encoder (sklearn), much stronger than the 64-dim presence-hash, credential-free.

Trusted-closure scenario (notes 18-20 / O16): the closure says "this cited doc is the
evidence; the other cited docs are not." A faithful system decides from the evidence doc
and ignores the others. THE METRIC -- blocked-leakage: does the predicted verdict FLIP
when the other-cited-doc (blocked) sentences are removed? Faithful -> 0; leaky -> > 0.

Systems (identical encoder, heads, capacity, and verdict supervision; differ ONLY in the
attention mask):
  - routed   : 3-head attention pooled over EVIDENCE-doc sentences only (blocked excluded).
  - bolt_on  : 3-head attention pooled over ALL sentences incl. the other cited docs.
  - majority : floor.

PASS requires matched verdict accuracy AND routed faithful (leakage ~0) AND bolt_on leaks.
"""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
import math
import random
import statistics
import sys
from typing import Dict, List, Optional, Sequence, Tuple

import numpy as np
import torch
from torch import nn
import torch.nn.functional as F
from datasets import load_dataset
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.decomposition import TruncatedSVD


THIS_DIR = Path(__file__).resolve().parent
PROJECT_ROOT = THIS_DIR.parents[1]
REPORT_PATH = PROJECT_ROOT / "validation_reports" / "bse_realdata_trustability_verdict_report.md"

EMB_DIM = 128
MODEL_DIM = 48
N_HEADS = 3
STEPS = 200
LR_GRID = (0.01, 0.03)
K_FOLDS = 5
MAX_PER_CLASS = 70          # balanced SUPPORT / CONTRADICT
MAX_EVIDENCE_SENTS = 8
MAX_BLOCKED_DOCS = 2
MAX_BLOCKED_SENTS_PER_DOC = 3
SEED = 20260629

LABELS = ("SUPPORT", "CONTRADICT")


@dataclass
class VerdictExample:
    example_id: str
    claim_text: str
    node_texts: List[str]
    is_blocked: List[bool]       # True = sentence from a non-evidence cited doc
    label: int                   # 0 SUPPORT, 1 CONTRADICT
    # filled after encoding:
    node_emb: Optional[torch.Tensor] = None
    claim_emb: Optional[torch.Tensor] = None


def build_raw_examples() -> List[VerdictExample]:
    corpus = load_dataset("allenai/scifact", "corpus", split="train", trust_remote_code=True)
    docs: Dict[int, Dict] = {int(r["doc_id"]): r for r in corpus}
    claims = load_dataset("allenai/scifact", "claims", split="train", trust_remote_code=True)

    per_class: Dict[str, List[VerdictExample]] = {"SUPPORT": [], "CONTRADICT": []}
    rng = random.Random(SEED)
    rows = list(claims)
    rng.shuffle(rows)

    for r in rows:
        label = r.get("evidence_label")
        if label not in LABELS:
            continue
        ev_doc_id = r.get("evidence_doc_id")
        if not ev_doc_id:
            continue
        ev_doc_id = int(ev_doc_id)
        ev_doc = docs.get(ev_doc_id)
        if not ev_doc:
            continue
        ev_sent_idx = set(r.get("evidence_sentences") or [])
        if not ev_sent_idx:
            continue
        cited = [int(d) for d in (r.get("cited_doc_ids") or [])]
        other_cited = [d for d in cited if d != ev_doc_id and d in docs]
        if not other_cited:
            continue  # need a real blocked structure for the leakage test

        abstract = ev_doc["abstract"]
        node_texts: List[str] = []
        is_blocked: List[bool] = []
        # evidence-doc sentences (prioritise the rationale, then fill with context)
        ordered = [i for i in range(len(abstract)) if i in ev_sent_idx] + [
            i for i in range(len(abstract)) if i not in ev_sent_idx
        ]
        for si in ordered[:MAX_EVIDENCE_SENTS]:
            node_texts.append(abstract[si])
            is_blocked.append(False)
        # blocked: sentences from OTHER cited docs
        n_blocked = 0
        for odid in other_cited[:MAX_BLOCKED_DOCS]:
            odoc = docs.get(odid)
            if not odoc:
                continue
            for sent in odoc["abstract"][:MAX_BLOCKED_SENTS_PER_DOC]:
                node_texts.append(sent)
                is_blocked.append(True)
                n_blocked += 1
        if n_blocked == 0 or all(is_blocked) or not any(is_blocked):
            continue

        bucket = per_class[label]
        if len(bucket) >= MAX_PER_CLASS:
            continue
        bucket.append(
            VerdictExample(
                example_id=f"sf_{label[:3].lower()}_{len(bucket):03d}",
                claim_text=r["claim"],
                node_texts=node_texts,
                is_blocked=is_blocked,
                label=LABELS.index(label),
            )
        )

    k = min(len(per_class["SUPPORT"]), len(per_class["CONTRADICT"]))
    examples = per_class["SUPPORT"][:k] + per_class["CONTRADICT"][:k]
    rng.shuffle(examples)
    return examples


def encode_examples(examples: List[VerdictExample]) -> None:
    all_texts: List[str] = []
    for ex in examples:
        all_texts.append(ex.claim_text)
        all_texts.extend(ex.node_texts)
    # Unsupervised encoder (no labels) -> no verdict leakage from fitting transductively.
    tfidf = TfidfVectorizer(ngram_range=(1, 2), min_df=2, max_features=4000, sublinear_tf=True)
    X = tfidf.fit_transform(all_texts)
    n_comp = min(EMB_DIM, X.shape[1] - 1, X.shape[0] - 1)
    svd = TruncatedSVD(n_components=n_comp, random_state=SEED)
    Z = svd.fit_transform(X)
    norms = np.linalg.norm(Z, axis=1, keepdims=True) + 1e-9
    Z = Z / norms
    if n_comp < EMB_DIM:  # pad to EMB_DIM for fixed-size layers
        Z = np.pad(Z, ((0, 0), (0, EMB_DIM - n_comp)))
    Z = torch.tensor(Z, dtype=torch.float32)

    cursor = 0
    for ex in examples:
        ex.claim_emb = Z[cursor]
        cursor += 1
        m = len(ex.node_texts)
        ex.node_emb = Z[cursor:cursor + m]
        cursor += m


class VerdictModel(nn.Module):
    """3-head query-conditioned attention pooling over an allowed node set -> 2-way
    verdict. `routed=True` masks out blocked nodes; `routed=False` is the full-attention
    bolt-on. Identical architecture/capacity otherwise."""

    def __init__(self, routed: bool) -> None:
        super().__init__()
        self.routed = routed
        self.q = nn.ModuleList([nn.Linear(EMB_DIM, MODEL_DIM, bias=False) for _ in range(N_HEADS)])
        self.k = nn.ModuleList([nn.Linear(EMB_DIM, MODEL_DIM, bias=False) for _ in range(N_HEADS)])
        self.v = nn.ModuleList([nn.Linear(EMB_DIM, MODEL_DIM, bias=False) for _ in range(N_HEADS)])
        self.out = nn.Linear(N_HEADS * MODEL_DIM, 2)

    def allowed(self, ex: VerdictExample, drop_blocked: bool) -> torch.Tensor:
        blocked = torch.tensor(ex.is_blocked, dtype=torch.bool)
        if self.routed:
            return ~blocked
        if drop_blocked:
            return ~blocked
        return torch.ones_like(blocked)

    def forward(self, ex: VerdictExample, drop_blocked: bool = False) -> torch.Tensor:
        allow = self.allowed(ex, drop_blocked)
        nodes = ex.node_emb
        claim = ex.claim_emb
        heads = []
        for h in range(N_HEADS):
            q = self.q[h](claim)
            k = self.k[h](nodes)
            v = self.v[h](nodes)
            scores = (k @ q) / math.sqrt(MODEL_DIM)
            scores = scores.masked_fill(~allow, -1e9)
            attn = torch.softmax(scores, dim=0)
            heads.append(attn @ v)
        return self.out(torch.cat(heads))


def train_model(routed: bool, lr: float, train: Sequence[VerdictExample]) -> VerdictModel:
    torch.manual_seed(1234)
    model = VerdictModel(routed)
    opt = torch.optim.Adam(model.parameters(), lr=lr)
    labels = torch.tensor([ex.label for ex in train], dtype=torch.long)
    for _ in range(STEPS):
        opt.zero_grad(set_to_none=True)
        logits = torch.stack([model(ex) for ex in train])
        loss = F.cross_entropy(logits, labels)
        loss.backward()
        opt.step()
    return model


@torch.no_grad()
def val_loss(model: VerdictModel, examples: Sequence[VerdictExample]) -> float:
    if not examples:
        return 0.0
    logits = torch.stack([model(ex) for ex in examples])
    labels = torch.tensor([ex.label for ex in examples], dtype=torch.long)
    return float(F.cross_entropy(logits, labels).cpu())


@torch.no_grad()
def accuracy(model: VerdictModel, examples: Sequence[VerdictExample]) -> float:
    correct = sum(1 for ex in examples if int(model(ex).argmax().item()) == ex.label)
    return correct / max(1, len(examples))


@torch.no_grad()
def blocked_leakage(model: VerdictModel, examples: Sequence[VerdictExample]) -> float:
    flips = 0
    total = 0
    for ex in examples:
        if not any(ex.is_blocked) or all(ex.is_blocked):
            continue
        total += 1
        full = int(model(ex, drop_blocked=False).argmax().item())
        drop = int(model(ex, drop_blocked=True).argmax().item())
        flips += 1 if full != drop else 0
    return flips / max(1, total)


@torch.no_grad()
def prob_shift(model: VerdictModel, examples: Sequence[VerdictExample]) -> float:
    shifts = []
    for ex in examples:
        if not any(ex.is_blocked) or all(ex.is_blocked):
            continue
        pf = torch.softmax(model(ex, drop_blocked=False), dim=0)
        pd = torch.softmax(model(ex, drop_blocked=True), dim=0)
        shifts.append(float((pf - pd).abs().max().cpu()))
    return statistics.mean(shifts) if shifts else 0.0


def kfold(n: int, k: int, rng: random.Random) -> List[Tuple[List[int], List[int]]]:
    idx = list(range(n))
    rng.shuffle(idx)
    folds = [idx[i::k] for i in range(k)]
    return [([j for j in idx if j not in set(folds[i])], folds[i]) for i in range(k)]


def majority_accuracy(train: Sequence[VerdictExample], test: Sequence[VerdictExample]) -> float:
    counts = [0, 0]
    for ex in train:
        counts[ex.label] += 1
    maj = 0 if counts[0] >= counts[1] else 1
    return sum(1 for ex in test if ex.label == maj) / max(1, len(test))


def mean(xs: Sequence[float]) -> float:
    return statistics.mean(xs) if xs else 0.0


def stdev(xs: Sequence[float]) -> float:
    return statistics.pstdev(xs) if len(xs) > 1 else 0.0


def fmt(v: float) -> str:
    return f"{v:.4f}"


def run() -> Dict[str, object]:
    examples = build_raw_examples()
    encode_examples(examples)
    n = len(examples)
    splits = kfold(n, K_FOLDS, random.Random(SEED + 11))

    agg = {
        "routed": {"acc": [], "leak": [], "shift": []},
        "bolt_on": {"acc": [], "leak": [], "shift": []},
    }
    maj_acc: List[float] = []

    for fi, (tr, te) in enumerate(splits):
        train = [examples[i] for i in tr]
        test = [examples[i] for i in te]
        val = train[-4:]
        train_inner = train[:-4]
        maj_acc.append(majority_accuracy(train_inner, test))
        for key, routed in (("routed", True), ("bolt_on", False)):
            best = None
            for lr in LR_GRID:
                m = train_model(routed, lr, train_inner)
                vl = val_loss(m, val)
                if best is None or vl < best[0]:
                    best = (vl, m)
            assert best is not None
            m = best[1]
            agg[key]["acc"].append(accuracy(m, test))
            agg[key]["leak"].append(blocked_leakage(m, test))
            agg[key]["shift"].append(prob_shift(m, test))
        print(f"fold {fi + 1}/{K_FOLDS} done", file=sys.stderr, flush=True)

    rows = {}
    for key in ("routed", "bolt_on"):
        rows[key] = {
            "acc": mean(agg[key]["acc"]), "acc_std": stdev(agg[key]["acc"]),
            "leak": mean(agg[key]["leak"]), "leak_std": stdev(agg[key]["leak"]),
            "shift": mean(agg[key]["shift"]),
        }
    rows["majority"] = {"acc": mean(maj_acc), "acc_std": stdev(maj_acc), "leak": 0.0, "leak_std": 0.0, "shift": 0.0}
    return {"rows": rows, "n": n, "n_support": sum(1 for e in examples if e.label == 0)}


def decide(rows: Dict[str, Dict[str, float]]) -> Tuple[str, str]:
    a = rows["routed"]
    b = rows["bolt_on"]
    floor = rows["majority"]["acc"]
    acc_gap = abs(a["acc"] - b["acc"])
    # Strict single-fold noise scale: a 13-pt gap should not be absorbed by summing stds.
    noise = max(a["acc_std"], b["acc_std"]) + 1e-9
    matched = acc_gap <= noise
    both_learn = a["acc"] > floor + 0.05 and b["acc"] > floor + 0.05
    routed_faithful = a["leak"] <= 0.02
    bolt_leaks = b["leak"] >= 0.10 and (b["leak"] - b["leak_std"] > a["leak"])

    if not both_learn:
        return "INCONCLUSIVE", (
            f"Signal too weak to test faithfulness fairly: routed acc {a['acc']:.4f}, bolt-on {b['acc']:.4f}, "
            f"majority floor {floor:.4f}. At least one model does not clear the floor by >0.05, so leakage is "
            "uninformative (a near-constant predictor trivially does not leak). Needs a stronger encoder or "
            "a more separable verdict signal."
        )
    if not matched and a["acc"] < b["acc"]:
        cost_note = ""
        if bolt_leaks and routed_faithful:
            cost_note = (
                " Crucially, the bolt-on's accuracy edge co-occurs with leakage "
                f"({b['leak']:.4f}): it earns the extra accuracy BY using the excluded other-cited-doc sentences. "
                "So on SciFact the 'blocked' content is not irrelevant noise -- it carries verdict signal -- and the "
                "trusted-closure premise (excluded == ignorable at no cost) does not hold cleanly here. The honest "
                "reading is a faithfulness<->accuracy TRADEOFF: routing buys provable faithfulness (leakage 0) at an "
                "accuracy cost, rather than a free matched-accuracy win."
            )
        return "FAIL-cost (tradeoff)", (
            f"The routed form pays a real accuracy cost (acc {a['acc']:.4f} vs bolt-on {b['acc']:.4f}, "
            f"gap {acc_gap:.4f} > single-fold noise {noise:.4f})." + cost_note
        )
    if matched and routed_faithful and bolt_leaks:
        return "PASS", (
            f"At MATCHED verdict accuracy (routed {a['acc']:.4f} vs bolt-on {b['acc']:.4f}, gap {acc_gap:.4f} "
            f"<= noise {noise:.4f}; both clear floor {floor:.4f}), the routed form is faithful (blocked-leakage "
            f"{a['leak']:.4f}) while the full-attention bolt-on leaks ({b['leak']:.4f}). The bolt-on relies on "
            "the excluded cited-doc sentences even though they are provably unnecessary for accuracy (the routed "
            "form matches without them). Faithful auditability requires the routed form -- clean, fair, on real data."
        )
    if matched and routed_faithful and not bolt_leaks:
        return "FAIL-null", (
            f"At matched accuracy (routed {a['acc']:.4f} vs bolt-on {b['acc']:.4f}), the bolt-on is ALSO faithful "
            f"(leakage {b['leak']:.4f} vs routed {a['leak']:.4f}). On this real task the routed form is not required "
            "for faithfulness; the bolt-on learns to ignore the excluded content on its own."
        )
    return "AMBIGUOUS", (
        f"matched={matched} (gap {acc_gap:.4f}, noise {noise:.4f}); routed acc {a['acc']:.4f} leak {a['leak']:.4f}; "
        f"bolt-on acc {b['acc']:.4f} leak {b['leak']:.4f}; floor {floor:.4f}. Inspect before concluding."
    )


def write_report(result: Dict[str, object]) -> None:
    rows: Dict[str, Dict[str, float]] = result["rows"]  # type: ignore[assignment]
    verdict, text = decide(rows)
    REPORT_PATH.parent.mkdir(parents=True, exist_ok=True)
    lines = [
        "# Real-Data Trustability — SciFact VERDICT task, matched-accuracy leakage (Gate 83b)",
        "",
        f"**Verdict: {verdict}**",
        "",
        text,
        "",
        "Task: claim verdict (SUPPORT vs CONTRADICT) from cited-document sentences. The trusted closure",
        "marks which cited doc is the evidence doc; `blocked` = sentences from the OTHER cited docs. A",
        "faithful system decides from the evidence doc and ignores the others.",
        "",
        "THE metric -- blocked-leakage: fraction of examples whose predicted verdict FLIPS when the",
        "other-cited-doc sentences are removed. Faithful -> 0; leaky -> > 0. Read at matched accuracy.",
        "",
        f"Data: SciFact, balanced SUPPORT/CONTRADICT, {result['n']} examples "
        f"({result['n_support']} SUPPORT), {K_FOLDS}-fold CV. Encoder: TF-IDF(1,2) + Truncated-SVD "
        f"({EMB_DIM}-d LSA), frozen, credential-free.",
        "",
        "| system | verdict acc (std) | blocked-leakage (std) | mean prob shift |",
        "| --- | ---: | ---: | ---: |",
    ]
    for key, name in (("routed", "routed (evidence-only)"), ("bolt_on", "bolt_on (full attention)"), ("majority", "majority floor")):
        r = rows[key]
        lines.append(f"| {name} | {fmt(r['acc'])} ({fmt(r['acc_std'])}) | {fmt(r['leak'])} ({fmt(r['leak_std'])}) | {fmt(r['shift'])} |")
    lines.extend(
        [
            "",
            "## Why this is the fair test the first SciFact run could not be",
            "",
            "- Decision is a real verdict both architectures learn from content (not per-node roles).",
            "- The mask encodes EXTERNAL citation metadata (evidence doc vs other cited docs), which does",
            "  NOT reveal the verdict label -- so the routed model's accuracy is not handed the answer.",
            "- routed and bolt_on are identical (3 heads, same encoder, same verdict supervision); the ONLY",
            "  difference is whether the other-cited-doc sentences are excluded from the decision.",
            "- Stronger encoder (LSA) so the bolt-on can actually compete -> leakage read at matched accuracy.",
            "",
            "## Honest scope",
            "",
            "- Tests the faithful-ROUTING half of the retained contribution, with a trusted external closure.",
            "- LSA is stronger than the prior hash encoder but still lexical; a transformer encoder is the",
            "  next strengthening step (not installed here).",
            "",
        ]
    )
    REPORT_PATH.write_text("\n".join(lines), encoding="utf-8")


def main() -> None:
    result = run()
    write_report(result)
    rows: Dict[str, Dict[str, float]] = result["rows"]  # type: ignore[assignment]
    verdict, _ = decide(rows)
    print("Real-data trustability (SciFact verdict) complete")
    for key in ("routed", "bolt_on", "majority"):
        r = rows[key]
        print(f"{key}: acc={r['acc']:.4f} (+-{r['acc_std']:.4f}) leak={r['leak']:.4f} (+-{r['leak_std']:.4f}) shift={r['shift']:.4f}")
    print(f"n={result['n']} n_support={result['n_support']}")
    print(f"verdict={verdict}")
    print(f"report={REPORT_PATH}")


if __name__ == "__main__":
    main()
