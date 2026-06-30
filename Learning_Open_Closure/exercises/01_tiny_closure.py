"""Tiny Open Closure lab: a forbidden shortcut helps IID and fails OOD.

Run from project root:
    python Learning_Open_Closure/exercises/01_tiny_closure.py
"""

from __future__ import annotations

from pathlib import Path
import sys

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))

from closure_router import ClosureExample, ClosureRouter, FullAttentionBaseline  # noqa: E402


DIM = 8


def unit(rng: np.random.Generator) -> np.ndarray:
    v = rng.standard_normal(DIM).astype(np.float32)
    return v / (np.linalg.norm(v) + 1e-9)


def make_examples(n: int, condition: str, seed: int) -> list[ClosureExample]:
    rng = np.random.default_rng(seed)
    cause_dir = unit(np.random.default_rng(1))
    support_dir = unit(np.random.default_rng(2))
    shortcut_dir = unit(np.random.default_rng(3))
    examples: list[ClosureExample] = []

    for _ in range(n):
        label = int(rng.integers(0, 2))
        ysign = 1.0 if label == 1 else -1.0
        shortcut_sign = ysign if condition != "ood" else -ysign

        allowed_primary = cause_dir * ysign + rng.standard_normal(DIM).astype(np.float32) * 0.55
        allowed_support = support_dir * (0.5 * ysign) + rng.standard_normal(DIM).astype(np.float32) * 0.65
        forbidden_shortcut = shortcut_dir * (2.0 * shortcut_sign) + rng.standard_normal(DIM).astype(np.float32) * 0.20

        examples.append(
            ClosureExample(
                node_vectors=np.stack([allowed_primary, allowed_support, forbidden_shortcut]).astype(np.float32),
                forbidden_mask=np.array([False, False, True]),
                label=label,
                query_vector=cause_dir.copy(),
                node_labels=["allowed_primary", "allowed_support", "FORBIDDEN_shortcut"],
            )
        )
    return examples


def main() -> None:
    train = make_examples(160, "iid", seed=10)
    iid = make_examples(100, "iid", seed=11)
    ood = make_examples(100, "ood", seed=12)

    router = ClosureRouter(input_dim=DIM, n_classes=2, seed=0).fit(train, epochs=120)
    bolton = FullAttentionBaseline(input_dim=DIM, n_classes=2, seed=0).fit(train, epochs=120)

    print("Tiny closure lab")
    print("----------------")
    print("The forbidden node is a strong shortcut in train/IID and reverses in OOD.\n")
    print("system                 IID acc   OOD acc   leakage")
    print(f"ClosureRouter          {router.accuracy(iid):.2f}      {router.accuracy(ood):.2f}      {router.audit(iid)['leakage_rate']:.2f}")
    print(f"FullAttentionBaseline  {bolton.accuracy(iid):.2f}      {bolton.accuracy(ood):.2f}      {bolton.audit(iid)['leakage_rate']:.2f}")
    print("\nReflection: which model learned the shortcut, and how can you tell?")


if __name__ == "__main__":
    main()

