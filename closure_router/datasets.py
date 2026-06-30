"""Synthetic dataset helpers for the demos.

Each example has ALLOWED nodes carrying a real (noisy) signal about the label, plus a FORBIDDEN
node carrying a cleaner "shortcut" signal that correlates with the label at a chosen strength.
At evaluation the shortcut correlation can be flipped (distribution shift) to expose any model
that relied on it.

These toy generators make the guarantee visible in seconds. Real use supplies real vectors.
"""

from __future__ import annotations

from typing import Dict, List

import numpy as np

from .core import ClosureExample


def make_closure_dataset(
    n_train: int = 150,
    n_eval: int = 200,
    input_dim: int = 16,
    n_allowed: int = 3,
    content_signal: float = 1.0,
    content_noise: float = 1.4,
    shortcut_mag: float = 3.0,
    shortcut_strength_train: float = 0.95,
    forbidden_label: str = "FORBIDDEN",
    allowed_label: str = "evidence",
    seed: int = 0,
) -> Dict[str, List[ClosureExample]]:
    """Return {'train', 'eval_iid', 'eval_shifted'} lists of ClosureExample.

    - Allowed nodes encode the label along a 'content' direction, but noisily, so an
      allowed-only model lands at moderate accuracy (not perfect, not chance).
    - The forbidden node encodes a clean shortcut along its own dedicated dimension; in train and
      eval_iid it aligns with the label at `shortcut_strength_train`; in eval_shifted that
      alignment is REVERSED, so any model that trusted it is now wrong.
    """
    rng = np.random.default_rng(seed)
    content_dir = rng.standard_normal(input_dim).astype(np.float32)
    content_dir /= np.linalg.norm(content_dir) + 1e-9
    shortcut_dim = input_dim - 1  # dedicated, near-orthogonal channel for the shortcut

    def build(n: int, shift: bool, sub_seed: int) -> List[ClosureExample]:
        r = np.random.default_rng(seed + sub_seed)
        out: List[ClosureExample] = []
        for _ in range(n):
            y = int(r.integers(0, 2))
            ysign = 1.0 if y == 1 else -1.0
            nodes = []
            for _a in range(n_allowed):
                vec = content_dir * (ysign * content_signal) + r.standard_normal(input_dim).astype(np.float32) * content_noise
                nodes.append(vec)
            # forbidden / shortcut node
            aligned = ysign if (r.random() < shortcut_strength_train) else -ysign
            if shift:
                aligned = -aligned  # distribution shift: shortcut<->label mapping reverses
            fvec = np.zeros(input_dim, dtype=np.float32)
            fvec[shortcut_dim] = aligned * shortcut_mag
            nodes.append(fvec)
            node_arr = np.stack(nodes).astype(np.float32)
            forbidden = np.array([False] * n_allowed + [True], dtype=bool)
            labels = [allowed_label] * n_allowed + [forbidden_label]
            out.append(
                ClosureExample(
                    node_vectors=node_arr,
                    forbidden_mask=forbidden,
                    label=y,
                    query_vector=content_dir.copy(),
                    node_labels=labels,
                )
            )
        return out

    return {
        "train": build(n_train, shift=False, sub_seed=1),
        "eval_iid": build(n_eval, shift=False, sub_seed=2),
        "eval_shifted": build(n_eval, shift=True, sub_seed=3),
    }
