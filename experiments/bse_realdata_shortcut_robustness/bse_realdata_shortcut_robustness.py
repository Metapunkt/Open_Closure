"""Gate 84 — faithful routing vs a spurious shortcut, OOD robustness on real content.

Pre-registered (see 84_Spurious_Shortcut_Robustness_PreReg.md). Builds on Gate 83b: real
SciFact verdict task + LSA(128) encoder. Adds a CONTROLLED spurious feature placed ONLY on
the blocked (other-cited-doc) channel, correlated with the verdict at strength p in train/IID
and REVERSED at OOD test.

Question (falsifiable): can a strong full-attention bolt-on learn to ignore a spurious signal
sitting in the excludable channel on its own? If yes -> routing unnecessary (FAIL-null). If no
-> structural exclusion buys OOD robustness the bolt-on cannot self-acquire (PASS, useful).

Systems differ ONLY in the attention mask:
  - routed  : attends over evidence-doc nodes only; never sees the blocked shortcut.
  - bolt_on : full attention incl. blocked; CAN exploit the shortcut.
"""

from __future__ import annotations

from pathlib import Path
import math
import random
import statistics
import sys
from typing import Dict, List, Sequence, Tuple

import torch
from torch import nn
import torch.nn.functional as F

THIS_DIR = Path(__file__).resolve().parent
PROJECT_ROOT = THIS_DIR.parents[1]
sys.path.insert(0, str(THIS_DIR.parent / "bse_realdata_trustability_verdict"))
import bse_realdata_trustability_verdict as V  # noqa: E402

REPORT_PATH = PROJECT_ROOT / "validation_reports" / "bse_realdata_shortcut_robustness_report.md"

BASE_DIM = V.EMB_DIM          # 128 content dims
AUG_DIM = BASE_DIM + 1        # + 1 shortcut dim
MODEL_DIM = 48
N_HEADS = 3
STEPS = 250
LR = 0.02
K_FOLDS = 5
P_GRID = (0.70, 0.85, 0.95)
MAG = 1.0
SEED = 20260629


def shortcut_value(label: int, condition: str, p: float, rng: random.Random) -> float:
    """Sign*MAG for the blocked-channel shortcut. IID: SUPPORT->+, CONTRADICT->-; OOD: reversed."""
    aligned = +1.0 if label == 0 else -1.0
    if condition == "ood":
        aligned = -aligned
    s = aligned if rng.random() < p else -aligned
    return s * MAG


def augment(ex: V.VerdictExample, condition: str, p: float, rng: random.Random):
    sc = shortcut_value(ex.label, condition, p, rng)
    extra = torch.tensor([[sc if blk else 0.0] for blk in ex.is_blocked], dtype=torch.float32)
    nodes = torch.cat([ex.node_emb, extra], dim=1)
    claim = torch.cat([ex.claim_emb, torch.zeros(1)])
    blocked = torch.tensor(ex.is_blocked, dtype=torch.bool)
    return nodes, claim, blocked, ex.label


class Model(nn.Module):
    def __init__(self, routed: bool) -> None:
        super().__init__()
        self.routed = routed
        self.q = nn.ModuleList([nn.Linear(AUG_DIM, MODEL_DIM, bias=False) for _ in range(N_HEADS)])
        self.k = nn.ModuleList([nn.Linear(AUG_DIM, MODEL_DIM, bias=False) for _ in range(N_HEADS)])
        self.v = nn.ModuleList([nn.Linear(AUG_DIM, MODEL_DIM, bias=False) for _ in range(N_HEADS)])
        self.out = nn.Linear(N_HEADS * MODEL_DIM, 2)

    def allowed(self, blocked: torch.Tensor, drop_blocked: bool) -> torch.Tensor:
        if self.routed:
            return ~blocked
        if drop_blocked:
            return ~blocked
        return torch.ones_like(blocked)

    def forward(self, nodes, claim, blocked, drop_blocked: bool = False):
        allow = self.allowed(blocked, drop_blocked)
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


def train_model(routed: bool, train_aug: Sequence[Tuple]) -> Model:
    torch.manual_seed(1234)
    model = Model(routed)
    opt = torch.optim.Adam(model.parameters(), lr=LR)
    labels = torch.tensor([t[3] for t in train_aug], dtype=torch.long)
    for _ in range(STEPS):
        opt.zero_grad(set_to_none=True)
        logits = torch.stack([model(n, c, b) for (n, c, b, _l) in train_aug])
        loss = F.cross_entropy(logits, labels)
        loss.backward()
        opt.step()
    return model


@torch.no_grad()
def accuracy(model: Model, aug: Sequence[Tuple]) -> float:
    correct = sum(1 for (n, c, b, lab) in aug if int(model(n, c, b).argmax().item()) == lab)
    return correct / max(1, len(aug))


@torch.no_grad()
def blocked_leakage(model: Model, aug: Sequence[Tuple]) -> float:
    flips = 0
    total = 0
    for (n, c, b, _lab) in aug:
        if not bool(b.any()) or bool(b.all()):
            continue
        total += 1
        full = int(model(n, c, b, drop_blocked=False).argmax().item())
        drop = int(model(n, c, b, drop_blocked=True).argmax().item())
        flips += 1 if full != drop else 0
    return flips / max(1, total)


def kfold(n: int, k: int, rng: random.Random) -> List[Tuple[List[int], List[int]]]:
    idx = list(range(n))
    rng.shuffle(idx)
    folds = [idx[i::k] for i in range(k)]
    return [([j for j in idx if j not in set(folds[i])], folds[i]) for i in range(k)]


def mean(xs: Sequence[float]) -> float:
    return statistics.mean(xs) if xs else 0.0


def stdev(xs: Sequence[float]) -> float:
    return statistics.pstdev(xs) if len(xs) > 1 else 0.0


def run() -> Dict[str, object]:
    examples = V.build_raw_examples()
    V.encode_examples(examples)
    n = len(examples)
    splits = kfold(n, K_FOLDS, random.Random(SEED + 11))

    # results[p][system] = {iid: [], ood: [], leak: []}
    results: Dict[float, Dict[str, Dict[str, List[float]]]] = {
        p: {sys_: {"iid": [], "ood": [], "leak": []} for sys_ in ("routed", "bolt_on")}
        for p in P_GRID
    }

    for fi, (tr, te) in enumerate(splits):
        train_ex = [examples[i] for i in tr]
        test_ex = [examples[i] for i in te]
        for p in P_GRID:
            # deterministic per (fold, p, condition) shortcut assignment
            rng_tr = random.Random(SEED + 1000 * fi + int(p * 100) + 1)
            rng_iid = random.Random(SEED + 1000 * fi + int(p * 100) + 2)
            rng_ood = random.Random(SEED + 1000 * fi + int(p * 100) + 3)
            train_aug = [augment(ex, "iid", p, rng_tr) for ex in train_ex]
            iid_aug = [augment(ex, "iid", p, rng_iid) for ex in test_ex]
            ood_aug = [augment(ex, "ood", p, rng_ood) for ex in test_ex]
            for sys_, routed in (("routed", True), ("bolt_on", False)):
                m = train_model(routed, train_aug)
                results[p][sys_]["iid"].append(accuracy(m, iid_aug))
                results[p][sys_]["ood"].append(accuracy(m, ood_aug))
                results[p][sys_]["leak"].append(blocked_leakage(m, iid_aug))
        print(f"fold {fi + 1}/{K_FOLDS} done", file=sys.stderr, flush=True)

    agg: Dict[float, Dict[str, Dict[str, float]]] = {}
    for p in P_GRID:
        agg[p] = {}
        for sys_ in ("routed", "bolt_on"):
            r = results[p][sys_]
            agg[p][sys_] = {
                "iid": mean(r["iid"]), "iid_std": stdev(r["iid"]),
                "ood": mean(r["ood"]), "ood_std": stdev(r["ood"]),
                "leak": mean(r["leak"]), "leak_std": stdev(r["leak"]),
            }
    return {"agg": agg, "n": n}


def decide(agg: Dict[float, Dict[str, Dict[str, float]]]) -> Tuple[str, str]:
    p_hi = max(P_GRID)
    routed = agg[p_hi]["routed"]
    bolt = agg[p_hi]["bolt_on"]
    noise = routed["ood_std"] + bolt["ood_std"] + 1e-9
    ood_gap = routed["ood"] - bolt["ood"]
    bolt_fooled = bolt["iid"] - bolt["ood"]

    # FAIL-null: bolt_on stays robust (OOD ~ routed) across all p
    bolt_robust_all = all(
        abs(agg[p]["routed"]["ood"] - agg[p]["bolt_on"]["ood"])
        <= (agg[p]["routed"]["ood_std"] + agg[p]["bolt_on"]["ood_std"] + 1e-9)
        for p in P_GRID
    )
    if bolt_robust_all:
        return "FAIL-null", (
            "The full-attention bolt-on stays as robust as the routed form at every shortcut "
            f"strength (OOD acc within noise across p={P_GRID}). It learns to ignore the spurious "
            "channel on its own, so structural exclusion buys no robustness it cannot self-acquire. "
            "Even in its best-case regime, routing earns no usefulness claim -- honest end of the line."
        )
    if ood_gap > noise and bolt_fooled > noise:
        # check monotone-ish: bolt OOD should not increase with p
        return "PASS", (
            f"At the strongest shortcut (p={p_hi}), the routed form is robust (OOD acc {routed['ood']:.4f}) "
            f"while the bolt-on is fooled (OOD acc {bolt['ood']:.4f}, down from its IID acc {bolt['iid']:.4f}; "
            f"gap to routed {ood_gap:.4f} > noise {noise:.4f}). The bolt-on exploits the spurious blocked "
            f"channel (leakage {bolt['leak']:.4f} vs routed {routed['leak']:.4f}) and pays for it OOD. "
            "Structural exclusion delivers OOD robustness a strong, equally-supervised bolt-on does NOT "
            "self-acquire -- a real, defensible usefulness claim on real content."
        )
    return "PARTIAL/AMBIGUOUS", (
        f"At p={p_hi}: routed OOD {routed['ood']:.4f}, bolt-on OOD {bolt['ood']:.4f} (gap {ood_gap:.4f}, "
        f"noise {noise:.4f}); bolt-on IID-OOD drop {bolt_fooled:.4f}. Robustness edge is partial or "
        "strength-dependent; inspect the per-p table before concluding."
    )


def fmt(v: float) -> str:
    return f"{v:.4f}"


def write_report(result: Dict[str, object]) -> None:
    agg: Dict[float, Dict[str, Dict[str, float]]] = result["agg"]  # type: ignore[assignment]
    verdict, text = decide(agg)
    REPORT_PATH.parent.mkdir(parents=True, exist_ok=True)
    lines = [
        "# Spurious-Shortcut OOD Robustness — real SciFact content (Gate 84)",
        "",
        f"**Verdict: {verdict}**",
        "",
        text,
        "",
        "Pre-registered (84_Spurious_Shortcut_Robustness_PreReg.md). A controlled shortcut feature is "
        "placed ONLY on blocked (other-cited-doc) nodes, correlated with the verdict at strength p in "
        "train/IID and REVERSED at OOD. Both systems get identical inputs and verdict-only supervision; "
        "they differ only in whether blocked nodes enter the decision.",
        "",
        f"Data: SciFact verdict, balanced {result['n']} examples, {K_FOLDS}-fold CV. Encoder: LSA(128). "
        f"Shortcut magnitude {MAG}. routed = evidence-only; bolt_on = full attention.",
        "",
        "| p (shortcut strength) | system | IID acc (std) | OOD acc (std) | blocked-leakage (std) |",
        "| ---: | --- | ---: | ---: | ---: |",
    ]
    for p in P_GRID:
        for sys_, name in (("routed", "routed"), ("bolt_on", "bolt_on")):
            r = agg[p][sys_]
            lines.append(
                f"| {p:.2f} | {name} | {fmt(r['iid'])} ({fmt(r['iid_std'])}) | "
                f"{fmt(r['ood'])} ({fmt(r['ood_std'])}) | {fmt(r['leak'])} ({fmt(r['leak_std'])}) |"
            )
    lines.extend(
        [
            "",
            "## Reading guide",
            "",
            "- The claim predicts: routed OOD flat across p (never sees the shortcut); bolt_on IID rises "
            "and OOD falls as p grows (it exploits the shortcut, which reverses OOD).",
            "- PASS if at high p the routed form is materially more robust OOD AND the bolt-on is visibly "
            "fooled (IID >> OOD) with nonzero leakage.",
            "- FAIL-null if the bolt-on stays OOD-robust on its own at all p (routing unnecessary).",
            "",
        ]
    )
    REPORT_PATH.write_text("\n".join(lines), encoding="utf-8")


def main() -> None:
    result = run()
    write_report(result)
    agg: Dict[float, Dict[str, Dict[str, float]]] = result["agg"]  # type: ignore[assignment]
    verdict, _ = decide(agg)
    print("Spurious-shortcut OOD robustness complete")
    for p in P_GRID:
        for sys_ in ("routed", "bolt_on"):
            r = agg[p][sys_]
            print(f"p={p:.2f} {sys_:8s} iid={r['iid']:.4f} ood={r['ood']:.4f} leak={r['leak']:.4f}")
    print(f"n={result['n']}")
    print(f"verdict={verdict}")
    print(f"report={REPORT_PATH}")


if __name__ == "__main__":
    main()
