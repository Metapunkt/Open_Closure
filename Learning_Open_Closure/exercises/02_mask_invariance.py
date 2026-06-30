"""Mask invariance lab: changing a forbidden node should not move ClosureRouter.

Run from project root:
    python Learning_Open_Closure/exercises/02_mask_invariance.py
"""

from __future__ import annotations

from pathlib import Path
import sys

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))

from closure_router import ClosureExample, ClosureRouter, FullAttentionBaseline  # noqa: E402


DIM = 8


def unit(seed: int) -> np.ndarray:
    rng = np.random.default_rng(seed)
    v = rng.standard_normal(DIM).astype(np.float32)
    return v / (np.linalg.norm(v) + 1e-9)


CAUSE = unit(1)
SHORTCUT = unit(2)


def make_examples(n: int, seed: int) -> list[ClosureExample]:
    rng = np.random.default_rng(seed)
    examples: list[ClosureExample] = []
    for _ in range(n):
        label = int(rng.integers(0, 2))
        ysign = 1.0 if label else -1.0
        allowed = CAUSE * (0.8 * ysign) + rng.standard_normal(DIM).astype(np.float32) * 0.6
        weak_context = CAUSE * (0.2 * ysign) + rng.standard_normal(DIM).astype(np.float32) * 0.7
        forbidden = SHORTCUT * (2.5 * ysign) + rng.standard_normal(DIM).astype(np.float32) * 0.15
        examples.append(
            ClosureExample(
                node_vectors=np.stack([allowed, weak_context, forbidden]).astype(np.float32),
                forbidden_mask=np.array([False, False, True]),
                label=label,
                query_vector=CAUSE.copy(),
                node_labels=["allowed", "weak_context", "FORBIDDEN_shortcut"],
            )
        )
    return examples


def mutate_forbidden(ex: ClosureExample) -> ClosureExample:
    mutated = ex.node_vectors.copy()
    mutated[2] = mutated[2] * -10.0 + unit(99) * 25.0
    return ClosureExample(
        node_vectors=mutated,
        forbidden_mask=ex.forbidden_mask.copy(),
        label=ex.label,
        query_vector=ex.query_vector.copy() if ex.query_vector is not None else None,
        node_labels=ex.node_labels,
    )


def max_shift(a: np.ndarray, b: np.ndarray) -> float:
    return float(np.abs(a - b).max())


def main() -> None:
    train = make_examples(180, seed=21)
    test = make_examples(30, seed=22)
    ex = test[0]
    changed = mutate_forbidden(ex)

    router = ClosureRouter(input_dim=DIM, n_classes=2, seed=3).fit(train, epochs=120)
    bolton = FullAttentionBaseline(input_dim=DIM, n_classes=2, seed=3).fit(train, epochs=120)

    router_shift = max_shift(router.predict_proba(ex), router.predict_proba(changed))
    bolton_shift = max_shift(bolton.predict_proba(ex), bolton.predict_proba(changed))

    print("Mask invariance lab")
    print("-------------------")
    print("Only the forbidden node was changed.\n")
    print(f"ClosureRouter probability shift:         {router_shift:.8f}")
    print(f"FullAttentionBaseline probability shift: {bolton_shift:.8f}")
    print("\nExpected: the routed model should be invariant or extremely close to invariant.")

    if router_shift > 1e-5:
        raise AssertionError("ClosureRouter moved after changing only a forbidden node.")


if __name__ == "__main__":
    main()

