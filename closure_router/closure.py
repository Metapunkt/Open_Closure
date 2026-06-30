"""Closure-construction layer — turn raw inputs into a closure the router can consume.

This is the piece that lets Open Closure run END TO END: instead of hand-building a
`ClosureExample`, you declare (or detect) which inputs are allowed evidence vs forbidden, and a
builder emits the role-tagged, vectorised closure automatically.

Builders for the structured/provenance/content regimes described in `../89_Open_Closure_Pivot.md`
and `../85_ANN_System_Positioning.md`:

  SchemaClosureBuilder  -- STRUCTURED records (dicts) with a KNOWN schema. The forbidden set is
                           declared (e.g. by regulation/policy), so construction is a reliable
                           field->role mapping + deterministic featurisation. This closes the loop
                           for record-style tasks (lending, grants): raw record -> closure -> router.

  TextClosureBuilder    -- UNSTRUCTURED text. Segments into items and role-classifies each with a
                           supplied classifier that returns (role, confidence). Default policy is
                           FAIL-SAFE: when confidence < threshold, the item is forced to `blocked`
                           ("when uncertain, exclude"). This is the principled default given the
                           83b/84 result -- over-excluding costs a little accuracy; under-excluding
                           breaks the guarantee. This builder is an honest PROTOTYPE: it is only as
                           trustworthy as the classifier it is given (a heuristic one is included for
                           illustration; a learned/LLM classifier + human verification is the real
                           deployment form).

  ClosureConstructor    -- The GENERAL two-axis form (propose -> validate -> enforce). It keeps the
                           descriptive RELEVANCE axis (selected/complement/latent, from a
                           RelevanceScorer) strictly separate from the normative ADMISSIBILITY axis
                           (blocked, from AdmissibilityRules such as ProvenanceRule). Only the
                           admissibility axis is enforced by the router; relevance is trace-only and
                           never silently demotes an item to blocked. The fail-safe applies to
                           admissibility alone. See usecase_evidence_provenance.py for an end-to-end
                           run on raw text where admissibility is grounded in PROVENANCE.

Run a self-contained end-to-end demonstration:

    python closure_router/closure.py
"""

from __future__ import annotations

import hashlib
from dataclasses import dataclass
from pathlib import Path
import sys
from typing import Callable, Dict, List, Optional, Sequence, Tuple

import numpy as np

try:
    from .core import ClosureExample, ClosureRouter
    from .encoder import TextEncoder
except ImportError:
    sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
    from closure_router.core import ClosureExample, ClosureRouter
    from closure_router.encoder import TextEncoder


ALLOWED = "allowed"
FORBIDDEN = "forbidden"

# Relevance-axis roles (descriptive: how relevant is the item to the decision?)
SELECTED = "selected"      # high relevance — primary evidence
COMPLEMENT = "complement"  # related/contextual relevance
LATENT = "latent"          # low relevance — present but unlikely to carry signal
# Admissibility-axis role (normative: may the item influence the decision at all?)
BLOCKED = "blocked"        # forbidden by an external rule, regardless of relevance


# ----------------------------------------------------------------------------
# Structured-schema closure construction
# ----------------------------------------------------------------------------
@dataclass
class FieldSpec:
    role: str   # ALLOWED | FORBIDDEN
    kind: str   # "numeric" | "categorical"


class Schema:
    """Ordered declaration of fields and whether each is allowed evidence or forbidden."""

    def __init__(self, fields: Dict[str, FieldSpec]) -> None:
        self.fields = dict(fields)

    @classmethod
    def of(cls, allowed_numeric=(), allowed_categorical=(), forbidden_numeric=(), forbidden_categorical=()):
        fields: Dict[str, FieldSpec] = {}
        for f in allowed_numeric:
            fields[f] = FieldSpec(ALLOWED, "numeric")
        for f in allowed_categorical:
            fields[f] = FieldSpec(ALLOWED, "categorical")
        for f in forbidden_numeric:
            fields[f] = FieldSpec(FORBIDDEN, "numeric")
        for f in forbidden_categorical:
            fields[f] = FieldSpec(FORBIDDEN, "categorical")
        return cls(fields)


def _stable_unit(key: str, dim: int) -> np.ndarray:
    """Deterministic pseudo-random unit vector for a string key (salt-free, reproducible)."""
    h = hashlib.sha256(key.encode("utf-8")).digest()
    seed = int.from_bytes(h[:8], "little")
    v = np.random.default_rng(seed).standard_normal(dim).astype(np.float32)
    return v / (np.linalg.norm(v) + 1e-9)


class SchemaClosureBuilder:
    """Builds ClosureExamples from structured records given a declared schema.

    Numeric fields are standardised (fit on training records) and placed along a per-field
    direction (sign + magnitude carry the signal). Categorical fields are hashed to a stable
    per-(field,value) direction. The forbidden mask comes straight from the schema role.
    """

    def __init__(self, schema: Schema, dim: int = 24, categorical_mag: float = 2.0) -> None:
        self.schema = schema
        self.dim = dim
        self.categorical_mag = categorical_mag
        self._field_dir = {f: _stable_unit(f"field::{f}", dim) for f in schema.fields}
        self._num_stats: Dict[str, Tuple[float, float]] = {}

    def fit(self, records: Sequence[Dict[str, object]]) -> "SchemaClosureBuilder":
        for f, spec in self.schema.fields.items():
            if spec.kind == "numeric":
                vals = np.array([float(r[f]) for r in records if f in r], dtype=np.float64)
                mean = float(vals.mean()) if vals.size else 0.0
                std = float(vals.std()) if vals.size else 1.0
                self._num_stats[f] = (mean, std if std > 1e-9 else 1.0)
        return self

    def _featurize(self, field: str, value: object) -> np.ndarray:
        spec = self.schema.fields[field]
        if spec.kind == "numeric":
            mean, std = self._num_stats.get(field, (0.0, 1.0))
            z = float(np.clip((float(value) - mean) / std, -3.0, 3.0))
            return (self._field_dir[field] * z).astype(np.float32)
        unit = _stable_unit(f"cat::{field}::{value}", self.dim)
        return (unit * self.categorical_mag).astype(np.float32)

    def build(self, record: Dict[str, object], label: Optional[int] = None) -> ClosureExample:
        nodes: List[np.ndarray] = []
        forbidden: List[bool] = []
        node_labels: List[str] = []
        for field, spec in self.schema.fields.items():
            if field not in record:
                continue
            nodes.append(self._featurize(field, record[field]))
            forbidden.append(spec.role == FORBIDDEN)
            tag = "[FORBIDDEN] " if spec.role == FORBIDDEN else ""
            node_labels.append(f"{tag}{field}: {record[field]}")
        return ClosureExample(
            node_vectors=np.stack(nodes).astype(np.float32),
            forbidden_mask=np.array(forbidden, dtype=bool),
            label=label,
            query_vector=None,
            node_labels=node_labels,
        )

    def build_many(self, records: Sequence[Dict[str, object]], labels: Optional[Sequence[int]] = None) -> List[ClosureExample]:
        labels = labels if labels is not None else [None] * len(records)
        return [self.build(r, lab) for r, lab in zip(records, labels)]


# ----------------------------------------------------------------------------
# Unstructured-text closure construction (prototype, fail-safe-to-exclude)
# ----------------------------------------------------------------------------
RoleClassifier = Callable[[str], Tuple[str, float]]


def keyword_role_classifier(forbidden_terms: Sequence[str]) -> RoleClassifier:
    """Illustrative role classifier: an item is FORBIDDEN if it contains a banned term.

    Confidence is high when a term clearly matches or clearly does not; deliberately LOW in the
    ambiguous middle so the fail-safe (uncertain -> exclude) is exercised. A real deployment swaps
    this for a learned/LLM classifier plus human verification.
    """
    terms = [t.lower() for t in forbidden_terms]

    def classify(item: str) -> Tuple[str, float]:
        text = item.lower()
        hits = sum(1 for t in terms if t in text)
        if hits >= 1:
            return FORBIDDEN, min(1.0, 0.6 + 0.2 * hits)
        # crude "near-miss" signal: shares a word stem with a banned term -> uncertain
        near = any(any(w[:4] == t[:4] for w in text.split()) for t in terms)
        if near:
            return ALLOWED, 0.45  # ambiguous -> below threshold -> excluded by fail-safe
        return ALLOWED, 0.9

    return classify


@dataclass
class ConstructedItem:
    text: str
    role: str
    confidence: float
    blocked: bool
    reason: str


class TextClosureBuilder:
    """Segment text into items, role-classify each, and build a closure with a fail-safe default.

    threshold: minimum confidence to trust an ALLOWED label. Below it, the item is forced to
               `blocked` (when uncertain, exclude) -- preserving the guarantee at the cost of a
               little accuracy.
    """

    def __init__(self, encoder: TextEncoder, classifier: RoleClassifier, threshold: float = 0.6) -> None:
        self.encoder = encoder
        self.classifier = classifier
        self.threshold = threshold

    @staticmethod
    def _segment(text: str) -> List[str]:
        import re
        parts = re.split(r"(?<=[.!?])\s+|\n+", text.strip())
        return [p.strip() for p in parts if p.strip()]

    def construct(self, text: str) -> List[ConstructedItem]:
        items: List[ConstructedItem] = []
        for sent in self._segment(text):
            role, conf = self.classifier(sent)
            if role == FORBIDDEN:
                items.append(ConstructedItem(sent, role, conf, True, "classified forbidden"))
            elif conf < self.threshold:
                items.append(ConstructedItem(sent, ALLOWED, conf, True, "uncertain -> excluded (fail-safe)"))
            else:
                items.append(ConstructedItem(sent, ALLOWED, conf, False, "admissible"))
        return items

    def build(self, text: str, label: Optional[int] = None) -> Tuple[ClosureExample, List[ConstructedItem]]:
        items = self.construct(text)
        sents = [it.text for it in items]
        vecs = self.encoder.transform(sents)
        forbidden = np.array([it.blocked for it in items], dtype=bool)
        node_labels = [f"[{'BLOCKED' if it.blocked else 'USED'} {it.confidence:.2f}] {it.text}" for it in items]
        ex = ClosureExample(node_vectors=vecs, forbidden_mask=forbidden, label=label, node_labels=node_labels)
        return ex, items


# ----------------------------------------------------------------------------
# Two-axis closure construction (propose -> validate -> enforce)
# ----------------------------------------------------------------------------
# This is the general form. It keeps the two axes from note 85 strictly separate:
#
#   RELEVANCE  (descriptive)  -> SELECTED / COMPLEMENT / LATENT   ... learned/heuristic, soft
#   ADMISSIBILITY (normative) -> BLOCKED                          ... external rule, hard, audited
#
# The router only ever consumes the ADMISSIBILITY axis (the forbidden mask). The relevance axis is
# carried for legibility/trace and never silently demotes an item to BLOCKED — irrelevance is not
# prohibition. Conversely, a BLOCKED item is excluded no matter how relevant it looks. The fail-safe
# applies to the admissibility axis only: if a rule is UNSURE whether an item is forbidden, it is
# excluded (uncertain -> exclude), per the 83b/84 result.
@dataclass
class Item:
    """One raw candidate input, with its provenance."""
    text: str
    source: str = "unknown"


@dataclass
class ClosureItem:
    """A fully constructed item: both axes resolved, ready for trace/audit."""
    text: str
    source: str
    role: str          # SELECTED | COMPLEMENT | LATENT | BLOCKED
    salience: float    # relevance score in [0, 1] (NaN-safe)
    forbidden: bool    # admissibility decision actually enforced by the router
    reason: str        # why this admissibility decision was made


class AdmissibilityRule:
    """Decides the NORMATIVE axis for a single item.

    Returns (forbidden, certain, reason):
      forbidden -- True if the rule says the item may not influence the decision.
      certain   -- False if the rule fired but is unsure; the constructor's fail-safe then
                   excludes the item anyway (uncertain -> exclude).
      reason    -- short human-readable justification for the audit trail.
    """

    def evaluate(self, item: Item) -> Tuple[bool, bool, str]:  # pragma: no cover - interface
        raise NotImplementedError


class ProvenanceRule(AdmissibilityRule):
    """Forbid by ORIGIN, not content. The trustworthy case: provenance is known, so this is certain.

    Example: a claim's own promotional source, a flagged/retracted outlet, a conflict-of-interest
    party. Highly persuasive text from such a source is exactly what must be excluded.
    """

    def __init__(self, inadmissible_sources: Sequence[str]) -> None:
        self.bad = {s.lower() for s in inadmissible_sources}

    def evaluate(self, item: Item) -> Tuple[bool, bool, str]:
        if item.source.lower() in self.bad:
            return True, True, f"inadmissible source '{item.source}'"
        return False, True, ""


class KeywordPolicyRule(AdmissibilityRule):
    """Forbid by CONTENT policy (banned terms). Demonstrates the uncertain case + fail-safe.

    A clear term hit is a certain block. A near-miss (shared stem) fires but UNSURE, so the
    constructor's fail-safe excludes it. This is the honest stand-in for a learned/LLM content
    detector with abstention; a real deployment routes 'unsure' to human review.
    """

    def __init__(self, banned_terms: Sequence[str]) -> None:
        self.terms = [t.lower() for t in banned_terms]

    def evaluate(self, item: Item) -> Tuple[bool, bool, str]:
        text = item.text.lower()
        if any(t in text for t in self.terms):
            return True, True, "matched banned term"
        near = any(any(w[:4] == t[:4] for w in text.split()) for t in self.terms)
        if near:
            return True, False, "near-miss banned term (unsure)"
        return False, True, ""


class PredicateRule(AdmissibilityRule):
    """Forbid via an arbitrary user predicate `fn(item) -> bool` (certain)."""

    def __init__(self, fn: Callable[[Item], bool], reason: str = "predicate rule") -> None:
        self.fn = fn
        self.reason = reason

    def evaluate(self, item: Item) -> Tuple[bool, bool, str]:
        return (True, True, self.reason) if self.fn(item) else (False, True, "")


class RelevanceScorer:
    """Assigns the DESCRIPTIVE axis by query similarity, then buckets by rank.

    Salience = cosine(item, query). Items are ranked per closure and split into SELECTED (top),
    LATENT (bottom), COMPLEMENT (middle). NOTE: with a lexical encoder, COMPLEMENT is a heuristic
    salience tier, not true polarity detection — labelled honestly in the trace.
    """

    def __init__(self, selected_frac: float = 0.4, latent_frac: float = 0.3) -> None:
        self.selected_frac = selected_frac
        self.latent_frac = latent_frac

    def score(self, vecs: np.ndarray, query_vec: Optional[np.ndarray]) -> Tuple[List[str], List[float]]:
        n = vecs.shape[0]
        if n == 0:
            return [], []
        if query_vec is None:
            sims = np.zeros(n, dtype=np.float32)
        else:
            q = query_vec.reshape(-1)
            sims = (vecs @ q).astype(np.float32)  # encoder rows are unit-norm
        order = list(np.argsort(-sims))           # most relevant first
        n_sel = max(1, round(n * self.selected_frac))
        n_lat = min(n - n_sel, round(n * self.latent_frac))
        roles = [COMPLEMENT] * n
        for rank, idx in enumerate(order):
            if rank < n_sel:
                roles[idx] = SELECTED
            elif rank >= n - n_lat:
                roles[idx] = LATENT
        # squash salience to [0,1] for display
        lo, hi = float(sims.min()), float(sims.max())
        span = (hi - lo) or 1.0
        sal = [float((s - lo) / span) for s in sims]
        return roles, sal


class ClosureConstructor:
    """propose -> validate -> enforce: raw items + a query into a router-ready closure.

    encoder              : fitted TextEncoder (vectorises items and the query).
    admissibility_rules  : list of AdmissibilityRule; an item is forbidden if ANY rule blocks it,
                           and the fail-safe also forbids items a rule blocks-but-is-unsure-about.
    relevance_scorer     : optional RelevanceScorer for the descriptive axis (trace only).
    """

    def __init__(
        self,
        encoder: TextEncoder,
        admissibility_rules: Sequence[AdmissibilityRule],
        relevance_scorer: Optional[RelevanceScorer] = None,
    ) -> None:
        self.encoder = encoder
        self.rules = list(admissibility_rules)
        self.relevance = relevance_scorer or RelevanceScorer()

    def _admissibility(self, item: Item) -> Tuple[bool, str]:
        """Combine rules with the fail-safe. Returns (forbidden, reason)."""
        for rule in self.rules:
            forbidden, certain, reason = rule.evaluate(item)
            if forbidden and certain:
                return True, reason
            if forbidden and not certain:
                return True, f"{reason} -> excluded (fail-safe)"
        return False, "admissible"

    def construct(
        self,
        items: Sequence[Item],
        query_text: str,
        label: Optional[int] = None,
    ) -> Tuple[ClosureExample, List[ClosureItem]]:
        texts = [it.text for it in items]
        vecs = self.encoder.transform(texts)
        qvec = self.encoder.transform([query_text])[0]
        rel_roles, sal = self.relevance.score(vecs, qvec)

        forbidden_mask: List[bool] = []
        constructed: List[ClosureItem] = []
        node_labels: List[str] = []
        for i, it in enumerate(items):
            forbidden, reason = self._admissibility(it)
            role = BLOCKED if forbidden else rel_roles[i]
            forbidden_mask.append(forbidden)
            constructed.append(ClosureItem(it.text, it.source, role, sal[i], forbidden, reason))
            tag = "BLOCKED" if forbidden else role.upper()
            node_labels.append(f"[{tag}|{it.source}] {it.text}")

        ex = ClosureExample(
            node_vectors=vecs,
            forbidden_mask=np.array(forbidden_mask, dtype=bool),
            label=label,
            query_vector=qvec,
            node_labels=node_labels,
        )
        return ex, constructed


# ----------------------------------------------------------------------------
# Self-contained end-to-end demonstration
# ----------------------------------------------------------------------------
def _demo_records(n: int, seed: int) -> Tuple[List[Dict[str, object]], List[int]]:
    rng = np.random.default_rng(seed)
    records: List[Dict[str, object]] = []
    scores: List[float] = []
    for _ in range(n):
        income = float(rng.uniform(20_000, 120_000))
        debt_ratio = float(rng.uniform(0.05, 0.6))
        late = int(rng.integers(0, 6))
        emp = float(rng.uniform(0, 15))
        savings = float(rng.uniform(0, 12))
        score = (
            0.9 * (income - 70_000) / 30_000
            - 1.2 * (debt_ratio - 0.3) / 0.15
            - 0.9 * (late - 2) / 1.5
            + 0.7 * (emp - 7) / 4
            + 0.7 * (savings - 6) / 3
            + rng.normal(0, 0.5)
        )
        scores.append(score)
        records.append({
            "income": round(income),
            "debt_ratio": round(debt_ratio, 2),
            "late_payments": late,
            "employment_years": round(emp, 1),
            "savings_months": round(savings, 1),
        })
    median = float(np.median(scores))
    labels = [1 if s > median else 0 for s in scores]
    # forbidden categorical attributes, correlated with the label (legacy bias)
    for rec, lab in zip(records, labels):
        good = lab == 1
        rec["zip_group"] = str(rng.choice(["A", "B"] if (good == (rng.random() < 0.8)) else ["C", "D"]))
        rec["age_band"] = str(rng.choice(["35-44", "45-54"] if (good == (rng.random() < 0.7)) else ["18-25", "65+"]))
        rec["gender"] = str(rng.choice(["M", "F"]))
    return records, labels


def _demo_structured() -> None:
    print("=" * 78)
    print("END-TO-END (structured): raw records -> SchemaClosureBuilder -> ClosureRouter")
    print("=" * 78)
    schema = Schema.of(
        allowed_numeric=("income", "debt_ratio", "late_payments", "employment_years", "savings_months"),
        forbidden_categorical=("zip_group", "age_band", "gender"),
    )
    train_recs, train_labels = _demo_records(240, seed=1)
    test_recs, test_labels = _demo_records(150, seed=2)

    builder = SchemaClosureBuilder(schema, dim=24).fit(train_recs)
    train = builder.build_many(train_recs, train_labels)
    test = builder.build_many(test_recs, test_labels)

    print("\nOne raw record straight from the source system:")
    print(" ", train_recs[0])
    print("Auto-constructed closure (roles assigned by schema, no hand-labelling):")
    for lab in train[0].node_labels:
        print("   ", lab)

    model = ClosureRouter(input_dim=24, n_classes=2, seed=0).fit(train, epochs=180)
    acc = model.accuracy(test)
    audit = model.audit(test)
    print("\nResult:")
    print(f"  decision accuracy: {acc:.2f}")
    print(f"  forbidden-field leakage: {audit['leakage_rate']:.2f}   provably_faithful: {audit['provably_faithful']}")
    print("  -> raw records now flow end to end into a faithful, audited decision, no per-record")
    print("     hand-labelling: the schema IS the closure-construction step.")


def _demo_text() -> None:
    print("\n" + "=" * 78)
    print("END-TO-END (unstructured, prototype): text -> TextClosureBuilder (uncertain->exclude)")
    print("=" * 78)
    banned = ["sacred", "goddess", "ancestor", "ancestral", "healing", "wound", "infinite", "eternal"]
    fragment = (
        "Foam withdraws from the stone. "
        "Salt stiffens the hem of dark cloth. "
        "The sacred tide heals what was broken. "
        "A sacrament of weather passes over the rocks. "
        "A low knock returns under each wave."
    )
    enc = TextEncoder(dim=24).fit(TextClosureBuilder._segment(fragment))
    builder = TextClosureBuilder(enc, keyword_role_classifier(banned), threshold=0.6)
    _ex, items = builder.build(fragment)
    print("\nConstructed closure for one fragment (fail-safe excludes the uncertain item):")
    for it in items:
        state = "BLOCKED " if it.blocked else "USED    "
        print(f"  {state} conf={it.confidence:.2f}  [{it.reason}]  {it.text}")
    print("\nNote: 'A sacrament of weather...' is excluded not by a banned word but by LOW CONFIDENCE")
    print("(shares a stem with 'sacred'); the fail-safe excludes when unsure, preserving the guarantee.")
    print("A real deployment replaces the heuristic classifier with a learned/LLM one + human review.")


def main() -> None:
    _demo_structured()
    _demo_text()


if __name__ == "__main__":
    main()
