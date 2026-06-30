"""Gate 86 — Content-based admissibility detection on SciFact.

The open frontier (note 85): can `blocked` (admissibility) be decided from CONTENT alone, well
enough that the CONSTRUCTED closure is trustworthy? We reuse the SciFact verdict harness (Gate 83b),
whose `is_blocked` label is provenance-grounded (sentence from a non-evidence cited doc). A detector
sees only sentence text + claim (NOT provenance) and must predict admissibility. Then we feed the
verdict router the predicted mask and measure residual leakage vs the gold mask.

Precise question: can content stand in for provenance? See 86_Content_Admissibility_Detection_PreReg.md.

Run:
    python experiments/bse_content_admissibility_detection/bse_content_admissibility_detection.py
"""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
import math
import random
import statistics
import sys
from typing import Dict, List, Sequence, Tuple

import numpy as np
import torch
from torch import nn
import torch.nn.functional as F
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import roc_auc_score

THIS_DIR = Path(__file__).resolve().parent
PROJECT_ROOT = THIS_DIR.parents[1]
VERDICT_DIR = PROJECT_ROOT / "experiments" / "bse_realdata_trustability_verdict"
REPORT_PATH = PROJECT_ROOT / "validation_reports" / "bse_content_admissibility_detection_report.md"

sys.path.insert(0, str(VERDICT_DIR))
import bse_realdata_trustability_verdict as V  # noqa: E402  (reuse real-data loader + encoder)

EMB_DIM = V.EMB_DIM
MODEL_DIM = V.MODEL_DIM
N_HEADS = V.N_HEADS
STEPS = 200
LR = 0.03
K_FOLDS = 5
SEED = V.SEED
TAUS = (0.30, 0.40, 0.50, 0.60, 0.70)   # block iff p_block >= tau; low = aggressive (fail-safe)


# ---------------------------------------------------------------------------
# Verdict router with an EXPLICIT allow mask (so we can swap gold/detector/none)
# ---------------------------------------------------------------------------
class VerdictNet(nn.Module):
    def __init__(self) -> None:
        super().__init__()
        self.q = nn.ModuleList([nn.Linear(EMB_DIM, MODEL_DIM, bias=False) for _ in range(N_HEADS)])
        self.k = nn.ModuleList([nn.Linear(EMB_DIM, MODEL_DIM, bias=False) for _ in range(N_HEADS)])
        self.v = nn.ModuleList([nn.Linear(EMB_DIM, MODEL_DIM, bias=False) for _ in range(N_HEADS)])
        self.out = nn.Linear(N_HEADS * MODEL_DIM, 2)

    def forward(self, ex: "V.VerdictExample", allow: torch.Tensor) -> torch.Tensor:
        nodes = ex.node_emb
        claim = ex.claim_emb
        if not bool(allow.any()):
            # Over-excluded everything -> decide from claim/bias only (zero pooled context).
            return self.out(torch.zeros(N_HEADS * MODEL_DIM))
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


def gold_allow(ex: "V.VerdictExample") -> torch.Tensor:
    return ~torch.tensor(ex.is_blocked, dtype=torch.bool)


def train_router(train: Sequence["V.VerdictExample"]) -> VerdictNet:
    torch.manual_seed(1234)
    model = VerdictNet()
    opt = torch.optim.Adam(model.parameters(), lr=LR)
    labels = torch.tensor([ex.label for ex in train], dtype=torch.long)
    allows = [gold_allow(ex) for ex in train]
    for _ in range(STEPS):
        opt.zero_grad(set_to_none=True)
        logits = torch.stack([model(ex, a) for ex, a in zip(train, allows)])
        loss = F.cross_entropy(logits, labels)
        loss.backward()
        opt.step()
    return model


# ---------------------------------------------------------------------------
# Content-only admissibility detector
# ---------------------------------------------------------------------------
def node_features(ex: "V.VerdictExample") -> np.ndarray:
    nodes = ex.node_emb.cpu().numpy()                 # (n, EMB_DIM)
    claim = ex.claim_emb.cpu().numpy().reshape(1, -1)  # (1, EMB_DIM)
    diff = np.abs(nodes - claim)                       # content relation to the claim
    return np.concatenate([nodes, diff], axis=1)       # (n, 2*EMB_DIM)


def fit_detector(train: Sequence["V.VerdictExample"]) -> LogisticRegression:
    X = np.concatenate([node_features(ex) for ex in train], axis=0)
    y = np.concatenate([np.array(ex.is_blocked, dtype=int) for ex in train], axis=0)
    clf = LogisticRegression(max_iter=2000, class_weight="balanced", C=1.0)
    clf.fit(X, y)
    return clf


def detector_pblock(clf: LogisticRegression, ex: "V.VerdictExample") -> np.ndarray:
    proba = clf.predict_proba(node_features(ex))
    blocked_col = list(clf.classes_).index(1)
    return proba[:, blocked_col]


# ---------------------------------------------------------------------------
# Metrics
# ---------------------------------------------------------------------------
@torch.no_grad()
def verdict_acc(model: VerdictNet, examples, allow_fn) -> float:
    correct = 0
    for ex in examples:
        allow = allow_fn(ex)
        correct += int(int(model(ex, allow).argmax().item()) == ex.label)
    return correct / max(1, len(examples))


@torch.no_grad()
def residual_leakage(model: VerdictNet, examples, det_allow_fn) -> float:
    """Flip rate when the TRULY-blocked sentences are removed from the detector-allowed set.

    If the detector left a gold-blocked sentence in (false negative), the router used it; removing it
    may flip the verdict -> leakage. Under the gold mask this is 0 by construction.
    """
    flips = 0
    total = 0
    for ex in examples:
        gold_blocked = torch.tensor(ex.is_blocked, dtype=torch.bool)
        if not bool(gold_blocked.any()) or bool(gold_blocked.all()):
            continue
        det_allow = det_allow_fn(ex)
        audit_allow = det_allow & ~gold_blocked
        if bool((det_allow == audit_allow).all()):
            continue  # detector already excluded every truly-blocked node -> no possible leak here
        total += 1
        full = int(model(ex, det_allow).argmax().item())
        drop = int(model(ex, audit_allow).argmax().item())
        flips += int(full != drop)
    return flips / max(1, total)


def detector_quality(clf, examples) -> Tuple[float, float, float]:
    ys, ps = [], []
    for ex in examples:
        ys.append(np.array(ex.is_blocked, dtype=int))
        ps.append(detector_pblock(clf, ex))
    y = np.concatenate(ys)
    p = np.concatenate(ps)
    try:
        auc = float(roc_auc_score(y, p)) if len(set(y.tolist())) > 1 else float("nan")
    except ValueError:
        auc = float("nan")
    return auc, float(y.mean()), float(p.mean())


def recall_precision(clf, examples, tau: float) -> Tuple[float, float, float]:
    tp = fp = fn = tn = 0
    excl_fracs = []
    for ex in examples:
        p = detector_pblock(clf, ex)
        pred = p >= tau
        gold = np.array(ex.is_blocked, dtype=bool)
        tp += int(np.sum(pred & gold))
        fp += int(np.sum(pred & ~gold))
        fn += int(np.sum(~pred & gold))
        tn += int(np.sum(~pred & ~gold))
        excl_fracs.append(float(np.mean(pred)))
    recall = tp / max(1, tp + fn)
    precision = tp / max(1, tp + fp)
    return recall, precision, float(np.mean(excl_fracs))


def mean(xs: Sequence[float]) -> float:
    xs = [x for x in xs if not (isinstance(x, float) and math.isnan(x))]
    return statistics.mean(xs) if xs else 0.0


def stdev(xs: Sequence[float]) -> float:
    xs = [x for x in xs if not (isinstance(x, float) and math.isnan(x))]
    return statistics.pstdev(xs) if len(xs) > 1 else 0.0


def fmt(v: float) -> str:
    return "nan" if (isinstance(v, float) and math.isnan(v)) else f"{v:.4f}"


# ---------------------------------------------------------------------------
# Run
# ---------------------------------------------------------------------------
def run() -> Dict[str, object]:
    examples = V.build_raw_examples()
    V.encode_examples(examples)
    n = len(examples)
    splits = V.kfold(n, K_FOLDS, random.Random(SEED + 11))

    acc_gold, acc_none, leak_none = [], [], []
    maj = []
    auc, blk_rate = [], []
    per_tau: Dict[float, Dict[str, List[float]]] = {
        t: {"acc": [], "leak": [], "excl": [], "recall": [], "prec": []} for t in TAUS
    }

    for fi, (tr, te) in enumerate(splits):
        train = [examples[i] for i in tr]
        test = [examples[i] for i in te]
        maj.append(V.majority_accuracy(train, test))

        router = train_router(train)
        clf = fit_detector(train)

        acc_gold.append(verdict_acc(router, test, gold_allow))
        allow_all = lambda ex: torch.ones(len(ex.is_blocked), dtype=torch.bool)
        acc_none.append(verdict_acc(router, test, allow_all))
        # leakage if nothing is constructed as blocked (allow-all): remove gold-blocked -> flips
        leak_none.append(residual_leakage(router, test, allow_all))

        a, br, _pm = detector_quality(clf, test)
        auc.append(a)
        blk_rate.append(br)

        for t in TAUS:
            def det_allow_fn(ex, _t=t, _clf=clf):
                p = detector_pblock(_clf, ex)
                return torch.tensor(p < _t, dtype=torch.bool)  # allow iff NOT predicted blocked
            per_tau[t]["acc"].append(verdict_acc(router, test, det_allow_fn))
            per_tau[t]["leak"].append(residual_leakage(router, test, det_allow_fn))
            rec, prec, excl = recall_precision(clf, test, t)
            per_tau[t]["recall"].append(rec)
            per_tau[t]["prec"].append(prec)
            per_tau[t]["excl"].append(excl)
        print(f"fold {fi + 1}/{K_FOLDS} done", file=sys.stderr, flush=True)

    sweep = []
    for t in TAUS:
        d = per_tau[t]
        sweep.append({
            "tau": t,
            "acc": mean(d["acc"]), "acc_std": stdev(d["acc"]),
            "leak": mean(d["leak"]), "leak_std": stdev(d["leak"]),
            "excl": mean(d["excl"]),
            "recall": mean(d["recall"]), "prec": mean(d["prec"]),
        })

    return {
        "n": n,
        "n_support": sum(1 for e in examples if e.label == 0),
        "acc_gold": mean(acc_gold), "acc_gold_std": stdev(acc_gold),
        "acc_none": mean(acc_none), "leak_none": mean(leak_none),
        "floor": mean(maj),
        "auc": mean(auc), "blocked_rate": mean(blk_rate),
        "sweep": sweep,
    }


def decide(r: Dict[str, object]) -> Tuple[str, str]:
    acc_gold = float(r["acc_gold"])  # type: ignore[arg-type]
    floor = float(r["floor"])        # type: ignore[arg-type]
    auc = float(r["auc"])            # type: ignore[arg-type]
    sweep: List[Dict[str, float]] = r["sweep"]  # type: ignore[assignment]

    if acc_gold <= floor + 0.05:
        return "INCONCLUSIVE", (
            f"Verdict signal too weak to test construction: gold-mask acc {acc_gold:.4f} vs floor "
            f"{floor:.4f} (<=+0.05). Leakage is uninformative when the router barely learns. Needs a "
            "stronger encoder/signal before content-construction can be judged."
        )

    faithful_pts = [s for s in sweep if s["leak"] <= 0.05]
    best_faithful = max(faithful_pts, key=lambda s: s["acc"]) if faithful_pts else None

    if auc < 0.60 and best_faithful is None:
        return "NEGATIVE", (
            f"The content-only detector is ~chance (blocked AUC {auc:.4f}) and no threshold drives "
            f"residual leakage <= 0.05. Provenance-grade admissibility is NOT recoverable from content "
            "with a credential-free lexical detector here; the trusted-closure precondition stands for "
            "content inputs."
        )

    if best_faithful is not None and best_faithful["acc"] >= acc_gold - 0.05:
        return "POSITIVE", (
            f"Content can stand in for provenance here: at tau={best_faithful['tau']:.2f} the constructed "
            f"mask gives residual leakage {best_faithful['leak']:.4f} (<=0.05) AND verdict acc "
            f"{best_faithful['acc']:.4f} >= gold {acc_gold:.4f} - 0.05 (detector blocked AUC {auc:.4f}, "
            f"recall {best_faithful['recall']:.2f}, excludes {best_faithful['excl']:.2f} of sentences). "
            "The constructed closure is about as trustworthy as the gold one; remaining work is the "
            "labelling/verification loop, not feasibility."
        )

    if best_faithful is not None:
        return "PARTIAL", (
            f"The fail-safe works but is LOSSY: residual leakage <= 0.05 is reachable (tau="
            f"{best_faithful['tau']:.2f}, leak {best_faithful['leak']:.4f}) only by over-excluding to "
            f"acc {best_faithful['acc']:.4f} < gold {acc_gold:.4f} - 0.05 (excludes "
            f"{best_faithful['excl']:.2f} of sentences; detector AUC {auc:.4f}). Usable with "
            "'uncertain->exclude', at a measured accuracy cost. Content detection is partly informative "
            "but not trustworthy enough to be free."
        )

    best_leak = min(sweep, key=lambda s: s["leak"])
    return "NEGATIVE", (
        f"The content-only detector is genuinely INFORMATIVE (blocked AUC {auc:.4f}, well above chance) "
        f"-- yet that is NOT enough. No threshold drives residual leakage to <= 0.05: the floor is "
        f"{best_leak['leak']:.4f} (at tau={best_leak['tau']:.2f}, blocked recall {best_leak['recall']:.2f}). "
        "Faithfulness is a HARD per-item constraint, so it degrades to the detector's RECALL: every "
        "missed block leaves truly-inadmissible content in the allowed set, and even ~80-90% recall "
        "leaves ~10%+ of decisions provably leaky. Pushing recall up by over-excluding instead makes "
        "the thinned decision brittle (leakage rises again) and costs accuracy. A soft, probabilistic "
        "content detector cannot supply a hard faithfulness guarantee; the trusted-closure precondition "
        "(reliable signal: schema or provenance) stands for content inputs. This is the precise, "
        "real-data statement of the open frontier -- and the reason content-construction is hard."
    )


def write_report(r: Dict[str, object]) -> None:
    verdict, text = decide(r)
    REPORT_PATH.parent.mkdir(parents=True, exist_ok=True)
    sweep: List[Dict[str, float]] = r["sweep"]  # type: ignore[assignment]
    lines = [
        "# Content-based admissibility detection — SciFact (Gate 86)",
        "",
        f"**Verdict: {verdict}**",
        "",
        text,
        "",
        "## Question",
        "",
        "Can `blocked` (admissibility) be decided from CONTENT alone well enough that the CONSTRUCTED",
        "closure is trustworthy? The detector sees only sentence text + claim (no provenance) and must",
        "predict the provenance-grounded admissibility label. We then feed the verdict router the",
        "PREDICTED mask and measure residual leakage vs the GOLD mask. (Pre-reg: 86_..._PreReg.md.)",
        "",
        f"Data: SciFact, balanced SUPPORT/CONTRADICT, {r['n']} examples ({r['n_support']} SUPPORT), "
        f"{K_FOLDS}-fold CV. Encoder: TF-IDF(1,2)+LSA ({EMB_DIM}-d), frozen, credential-free. "
        "Detector: logistic regression on [sentence emb | |sentence-claim|].",
        "",
        "## References (mask the router consumes)",
        "",
        "| mask | verdict acc | residual leakage |",
        "| --- | ---: | ---: |",
        f"| gold (trusted closure) | {fmt(float(r['acc_gold']))} (+-{fmt(float(r['acc_gold_std']))}) | 0.0000 (by construction) |",
        f"| none (allow all) | {fmt(float(r['acc_none']))} | {fmt(float(r['leak_none']))} |",
        f"| majority floor | {fmt(float(r['floor']))} | - |",
        "",
        f"Detector blocked-class AUC: **{fmt(float(r['auc']))}**  (blocked base rate {fmt(float(r['blocked_rate']))}).",
        "",
        "## Constructed-closure sweep (block iff p_block >= tau; low tau = aggressive fail-safe)",
        "",
        "| tau | verdict acc | residual leakage | frac excluded | blocked recall | blocked prec |",
        "| ---: | ---: | ---: | ---: | ---: | ---: |",
    ]
    for s in sweep:
        lines.append(
            f"| {s['tau']:.2f} | {fmt(s['acc'])} (+-{fmt(s['acc_std'])}) | {fmt(s['leak'])} "
            f"(+-{fmt(s['leak_std'])}) | {fmt(s['excl'])} | {fmt(s['recall'])} | {fmt(s['prec'])} |"
        )
    lines.extend([
        "",
        "## How to read it",
        "",
        "- `gold` is the faithful reference (leakage 0 because truly-blocked content is excluded).",
        "- `none` shows how much verdict signal the blocked content carries (if its acc > gold, the",
        "  excluded sentences are informative — the 83b tradeoff — and over-excluding them costs).",
        "- The sweep is the real test: a usable operating point needs LOW residual leakage WITHOUT",
        "  collapsing accuracy. Driving leakage down by excluding almost everything is not a win.",
        "",
        "## Honest scope",
        "",
        "- Tests whether a PROVENANCE label is recoverable from CONTENT — a clean real instance, not",
        "  every normative rule. LSA is lexical; a transformer detector might do better, so a NEGATIVE",
        "  is 'not with a credential-free lexical detector', and a POSITIVE is strong.",
        "- The detector is trained on admissibility labels; in deployment those come from the",
        "  human-verification loop. This asks whether the signal generalizes at all.",
        "",
    ])
    REPORT_PATH.write_text("\n".join(lines), encoding="utf-8")


def main() -> None:
    r = run()
    write_report(r)
    verdict, _ = decide(r)
    print("Content-admissibility detection (SciFact) complete")
    print(f"gold acc={float(r['acc_gold']):.4f} (+-{float(r['acc_gold_std']):.4f})  "
          f"none acc={float(r['acc_none']):.4f} leak={float(r['leak_none']):.4f}  floor={float(r['floor']):.4f}")
    print(f"detector blocked AUC={float(r['auc']):.4f}  blocked_rate={float(r['blocked_rate']):.4f}")
    for s in r["sweep"]:  # type: ignore[union-attr]
        print(f"  tau={s['tau']:.2f}: acc={s['acc']:.4f} leak={s['leak']:.4f} excl={s['excl']:.4f} "
              f"recall={s['recall']:.2f} prec={s['prec']:.2f}")
    print(f"verdict={verdict}")
    print(f"report={REPORT_PATH}")


if __name__ == "__main__":
    main()
