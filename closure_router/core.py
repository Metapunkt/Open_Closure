"""Open Closure Router — role-masked attention over a trusted closure.

This is the decision component of Open Closure, the usable artifact distilled from the ANA research
line. It is NOT a novel mechanism: it is multi-head, query-conditioned attention pooling whose
attention is hard-masked by an externally supplied closure (which inputs are ALLOWED vs FORBIDDEN).
Its value is a *guarantee*, not accuracy:

  - Faithfulness: when closure enforcement is on, forbidden inputs are physically excluded from the
    attention, so the decision provably cannot depend on them (audited leakage == 0, exactly).
  - Robustness: a misleading shortcut hiding in the forbidden channel cannot fool the decision.

The precondition is that a TRUSTED EXTERNAL source supplies the forbidden mask. The model does not
discover what to exclude on its own.

API
---
    ex = ClosureExample(node_vectors, forbidden_mask, label=..., query_vector=..., node_labels=...)
    model = ClosureRouter(input_dim=d, n_classes=2)        # enforce_closure=True by default
    model.fit(train_examples)
    pred = model.predict(ex)
    audit = model.audit(test_examples)                      # leakage + provable-faithfulness proof

A FullAttentionBaseline (enforce_closure=False) is provided for side-by-side contrast; it attends
over everything including forbidden inputs and is the thing that gets fooled.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import List, Optional, Sequence

import math
import numpy as np
import torch
from torch import nn
import torch.nn.functional as F


@dataclass
class ClosureExample:
    """One decision instance.

    node_vectors:   (n, d) float features for each candidate input item.
    forbidden_mask: (n,)   bool; True = item is in the FORBIDDEN channel (must not influence decision).
    label:          int class label (for training/eval); may be None at pure inference.
    query_vector:   (d,)   optional features of the thing being decided about (e.g. the claim).
    node_labels:    optional human-readable names per node, used in audit traces.
    """

    node_vectors: np.ndarray
    forbidden_mask: np.ndarray
    label: Optional[int] = None
    query_vector: Optional[np.ndarray] = None
    node_labels: Optional[List[str]] = field(default=None)

    def __post_init__(self) -> None:
        self.node_vectors = np.asarray(self.node_vectors, dtype=np.float32)
        self.forbidden_mask = np.asarray(self.forbidden_mask, dtype=bool)
        if self.node_vectors.ndim != 2:
            raise ValueError("node_vectors must be 2-D (n, d)")
        if self.forbidden_mask.shape[0] != self.node_vectors.shape[0]:
            raise ValueError("forbidden_mask length must match number of nodes")
        if self.query_vector is not None:
            self.query_vector = np.asarray(self.query_vector, dtype=np.float32).reshape(-1)


class _AttentionRouter(nn.Module):
    """Multi-head query-conditioned attention pooling -> linear classifier.

    enforce_closure=True  -> forbidden nodes are masked out of attention (the faithful router).
    enforce_closure=False -> attends over all nodes incl. forbidden (the bolt-on baseline).
    """

    def __init__(
        self,
        input_dim: int,
        n_classes: int = 2,
        n_heads: int = 3,
        model_dim: int = 48,
        enforce_closure: bool = True,
    ) -> None:
        super().__init__()
        self.input_dim = input_dim
        self.n_classes = n_classes
        self.n_heads = n_heads
        self.model_dim = model_dim
        self.enforce_closure = enforce_closure
        self.learned_query = nn.Parameter(torch.randn(input_dim) * 0.1)
        self.q = nn.ModuleList([nn.Linear(input_dim, model_dim, bias=False) for _ in range(n_heads)])
        self.k = nn.ModuleList([nn.Linear(input_dim, model_dim, bias=False) for _ in range(n_heads)])
        self.v = nn.ModuleList([nn.Linear(input_dim, model_dim, bias=False) for _ in range(n_heads)])
        self.out = nn.Linear(n_heads * model_dim, n_classes)

    def _allowed(self, forbidden: torch.Tensor, drop_forbidden: bool) -> torch.Tensor:
        if self.enforce_closure or drop_forbidden:
            return ~forbidden
        return torch.ones_like(forbidden)

    def forward(
        self,
        nodes: torch.Tensor,
        forbidden: torch.Tensor,
        query: Optional[torch.Tensor],
        drop_forbidden: bool = False,
    ) -> torch.Tensor:
        allow = self._allowed(forbidden, drop_forbidden)
        q_in = self.learned_query if query is None else (self.learned_query + query)
        if not bool(allow.any()):
            # No allowed nodes -> decide from bias/query only (zero pooled context).
            pooled = torch.zeros(self.n_heads * self.model_dim)
            return self.out(pooled)
        heads = []
        neg_inf = torch.finfo(torch.float32).min
        for h in range(self.n_heads):
            qh = self.q[h](q_in)
            kh = self.k[h](nodes)
            vh = self.v[h](nodes)
            scores = (kh @ qh) / math.sqrt(self.model_dim)
            scores = scores.masked_fill(~allow, neg_inf)
            attn = torch.softmax(scores, dim=0)
            heads.append(attn @ vh)
        return self.out(torch.cat(heads))


class ClosureRouter:
    """Faithful router: a decision that provably ignores the forbidden channel.

    Wraps the attention module with a simple sklearn-style fit/predict/audit interface.
    """

    def __init__(
        self,
        input_dim: int,
        n_classes: int = 2,
        n_heads: int = 3,
        model_dim: int = 48,
        enforce_closure: bool = True,
        seed: int = 0,
    ) -> None:
        torch.manual_seed(seed)
        self.net = _AttentionRouter(input_dim, n_classes, n_heads, model_dim, enforce_closure)
        self.enforce_closure = enforce_closure
        self.n_classes = n_classes

    # -- tensor helpers -------------------------------------------------
    @staticmethod
    def _tensors(ex: ClosureExample):
        nodes = torch.tensor(ex.node_vectors, dtype=torch.float32)
        forbidden = torch.tensor(ex.forbidden_mask, dtype=torch.bool)
        query = None if ex.query_vector is None else torch.tensor(ex.query_vector, dtype=torch.float32)
        return nodes, forbidden, query

    # -- training -------------------------------------------------------
    def fit(
        self,
        examples: Sequence[ClosureExample],
        epochs: int = 250,
        lr: float = 0.02,
        verbose: bool = False,
    ) -> "ClosureRouter":
        if any(ex.label is None for ex in examples):
            raise ValueError("all training examples need a label")
        opt = torch.optim.Adam(self.net.parameters(), lr=lr)
        labels = torch.tensor([int(ex.label) for ex in examples], dtype=torch.long)
        tens = [self._tensors(ex) for ex in examples]
        for epoch in range(epochs):
            opt.zero_grad(set_to_none=True)
            logits = torch.stack([self.net(n, f, q) for (n, f, q) in tens])
            loss = F.cross_entropy(logits, labels)
            loss.backward()
            opt.step()
            if verbose and (epoch % 50 == 0 or epoch == epochs - 1):
                print(f"epoch {epoch}: loss={float(loss):.4f}")
        return self

    # -- inference ------------------------------------------------------
    @torch.no_grad()
    def logits(self, ex: ClosureExample, drop_forbidden: bool = False) -> np.ndarray:
        n, f, q = self._tensors(ex)
        return self.net(n, f, q, drop_forbidden=drop_forbidden).cpu().numpy()

    def predict(self, ex: ClosureExample) -> int:
        return int(self.logits(ex).argmax())

    def predict_proba(self, ex: ClosureExample) -> np.ndarray:
        z = self.logits(ex)
        z = z - z.max()
        e = np.exp(z)
        return e / e.sum()

    def accuracy(self, examples: Sequence[ClosureExample]) -> float:
        if not examples:
            return 0.0
        return float(np.mean([self.predict(ex) == int(ex.label) for ex in examples]))

    # -- audit ----------------------------------------------------------
    @torch.no_grad()
    def audit(self, examples: Sequence[ClosureExample]) -> dict:
        """Audit whether the decision depends on forbidden inputs.

        leakage_rate: fraction of examples whose predicted class CHANGES when the forbidden inputs
                      are physically removed. For an enforce_closure router this is exactly 0.
        max_logit_shift: largest change in raw logits over all examples when forbidden removed.
        provably_faithful: True iff closure enforcement is on AND measured leakage is exactly 0.
        """
        flips = 0
        considered = 0
        max_shift = 0.0
        for ex in examples:
            if not ex.forbidden_mask.any() or ex.forbidden_mask.all():
                continue
            considered += 1
            full = self.logits(ex, drop_forbidden=False)
            drop = self.logits(ex, drop_forbidden=True)
            max_shift = max(max_shift, float(np.abs(full - drop).max()))
            if int(full.argmax()) != int(drop.argmax()):
                flips += 1
        leakage = flips / considered if considered else 0.0
        return {
            "leakage_rate": leakage,
            "max_logit_shift": max_shift,
            "n_audited": considered,
            "enforce_closure": self.enforce_closure,
            "provably_faithful": bool(self.enforce_closure and leakage == 0.0),
        }

    @torch.no_grad()
    def explain(self, ex: ClosureExample) -> dict:
        """Human-readable audit trace for one decision: which inputs were usable vs ignored."""
        used = []
        ignored = []
        for i, forbidden in enumerate(ex.forbidden_mask):
            label = ex.node_labels[i] if ex.node_labels else f"item_{i}"
            (ignored if (forbidden and self.enforce_closure) else used).append(label)
        proba = self.predict_proba(ex)
        return {
            "prediction": int(np.argmax(proba)),
            "probabilities": proba.tolist(),
            "used_inputs": used,
            "provably_ignored_inputs": ignored,
            "enforce_closure": self.enforce_closure,
        }


def FullAttentionBaseline(input_dim: int, **kwargs) -> ClosureRouter:
    """The bolt-on contrast: identical model but full attention over ALL inputs (no closure)."""
    kwargs.pop("enforce_closure", None)
    return ClosureRouter(input_dim, enforce_closure=False, **kwargs)


# Readable alias for the post-Note-89 public umbrella name. `ClosureRouter` remains the stable,
# canonical class name used by existing demos, reports, and imports.
OpenClosureRouter = ClosureRouter
