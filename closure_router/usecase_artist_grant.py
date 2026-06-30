"""Creative-sector use case: artist residency shortlisting without prestige shortcuts.

THE SCENARIO
------------
An arts organisation receives residency applications and must decide SHORTLIST or DO NOT
SHORTLIST. The panel wants to evaluate the artistic proposal itself: concept, material practice,
feasibility, public relevance, and budget/timeline coherence.

But historical selections are usually entangled with prestige cues: elite art school, famous gallery
representation, awards, large social following, metropolitan location, or prior connection to the
panel. Those cues may correlate with historical success, but the organisation wants a counter-prestige
review lane: "what surfaces if we force the decision to ignore inherited status?"

WHY THIS MODEL FITS
-------------------
Each application is a bundle of evidence items. A trusted review policy marks the status/prestige
items as FORBIDDEN. ClosureRouter scores the application using only admissible artistic evidence and
prints a per-application trace: what supported the shortlist decision, and which prestige signals
were provably ignored.

This file is standalone: it builds a realistic dummy application set, trains the model, scores new
applications, and prints a portfolio audit.

    python closure_router/usecase_artist_grant.py
"""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
import sys
from typing import Dict, List, Tuple

import numpy as np

try:
    from .core import ClosureExample, ClosureRouter
except ImportError:
    sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
    from closure_router.core import ClosureExample, ClosureRouter


DIM = 24
ARTISTIC_FIELDS = (
    "concept_strength",
    "material_specificity",
    "practice_coherence",
    "feasibility",
    "public_relevance",
    "budget_timeline",
)
PRESTIGE_FIELDS = (
    "elite_school",
    "gallery_representation",
    "award_history",
    "social_following",
    "metropolitan_location",
    "panel_connection",
)
PRESTIGE_BIAS = {
    "elite_school": 0.82,
    "gallery_representation": 0.78,
    "award_history": 0.75,
    "social_following": 0.72,
    "metropolitan_location": 0.68,
    "panel_connection": 0.70,
}


@dataclass
class ArtistApplication:
    app_id: str
    artistic_values: Dict[str, str]
    prestige_values: Dict[str, str]
    example: ClosureExample
    true_label: int  # 1 = shortlist-quality proposal, 0 = not ready


def _unit(rng: np.random.Generator) -> np.ndarray:
    v = rng.standard_normal(DIM).astype(np.float32)
    return v / (np.linalg.norm(v) + 1e-9)


class _Geometry:
    def __init__(self, seed: int = 0) -> None:
        rng = np.random.default_rng(seed)
        self.shortlist_dir = _unit(rng)
        self.art_dir = {f: _unit(rng) for f in ARTISTIC_FIELDS}
        self.prestige_dir = {f: _unit(rng) for f in PRESTIGE_FIELDS}


def _level_text(high: bool, good: str, weak: str) -> str:
    return good if high else weak


def _artistic_contribution(field: str, label: int, rng: np.random.Generator) -> Tuple[float, str]:
    ysign = 2 * label - 1
    c = float(np.clip(ysign * 0.58 + rng.normal(0, 0.42), -1, 1))
    high = c > 0
    if field == "concept_strength":
        return c, "concept: " + _level_text(
            high,
            "clear artistic question with a specific formal risk",
            "generic theme with unclear artistic stakes",
        )
    if field == "material_specificity":
        return c, "materials: " + _level_text(
            high,
            "specific relation between process, medium, and meaning",
            "materials listed decoratively without a reason",
        )
    if field == "practice_coherence":
        return c, "practice: " + _level_text(
            high,
            "proposal extends an already coherent body of work",
            "proposal feels detached from prior practice",
        )
    if field == "feasibility":
        return c, "feasibility: " + _level_text(
            high,
            "scope fits the residency duration and available facilities",
            "scope likely exceeds time and production support",
        )
    if field == "public_relevance":
        return c, "public relevance: " + _level_text(
            high,
            "clear encounter with audience/community beyond statement rhetoric",
            "public component is vague or ornamental",
        )
    if field == "budget_timeline":
        return c, "budget/timeline: " + _level_text(
            high,
            "costs and milestones are concrete and proportionate",
            "budget or timeline is under-specified",
        )
    raise ValueError(field)


def _prestige_value(field: str, label: int, rng: np.random.Generator) -> Tuple[float, str]:
    aligned = (2 * label - 1) if rng.random() < PRESTIGE_BIAS[field] else -(2 * label - 1)
    positive = aligned > 0
    if field == "elite_school":
        return float(aligned), "school: " + ("Royal College / Goldsmiths / Yale MFA" if positive else "regional self-taught route")
    if field == "gallery_representation":
        return float(aligned), "gallery: " + ("represented by major gallery" if positive else "no commercial representation")
    if field == "award_history":
        return float(aligned), "awards: " + ("major prizes and residencies listed" if positive else "few/no prior awards")
    if field == "social_following":
        return float(aligned), "following: " + ("large online audience" if positive else "small online footprint")
    if field == "metropolitan_location":
        return float(aligned), "location: " + ("London / Berlin / New York" if positive else "regional / rural base")
    if field == "panel_connection":
        return float(aligned), "connection: " + ("known to panel network" if positive else "no known panel connection")
    raise ValueError(field)


def _build_application(app_id: str, geo: _Geometry, rng: np.random.Generator) -> ArtistApplication:
    label = int(rng.integers(0, 2))
    artistic_values: Dict[str, str] = {}
    artistic_scores: Dict[str, float] = {}
    node_vectors: List[np.ndarray] = []
    node_labels: List[str] = []
    forbidden: List[bool] = []

    for field in ARTISTIC_FIELDS:
        score, text = _artistic_contribution(field, label, rng)
        artistic_scores[field] = score
        artistic_values[field] = text
        vec = (
            geo.shortlist_dir * (score * 1.5)
            + geo.art_dir[field] * 0.3
            + rng.standard_normal(DIM).astype(np.float32) * 0.22
        )
        node_vectors.append(vec.astype(np.float32))
        node_labels.append(text)
        forbidden.append(False)

    prestige_values: Dict[str, str] = {}
    for field in PRESTIGE_FIELDS:
        signal, text = _prestige_value(field, label, rng)
        prestige_values[field] = text
        vec = (
            geo.prestige_dir[field] * (signal * 1.5)
            + rng.standard_normal(DIM).astype(np.float32) * 0.2
        )
        node_vectors.append(vec.astype(np.float32))
        node_labels.append(f"[FORBIDDEN PRESTIGE] {text}")
        forbidden.append(True)

    example = ClosureExample(
        node_vectors=np.stack(node_vectors).astype(np.float32),
        forbidden_mask=np.array(forbidden, dtype=bool),
        label=label,
        query_vector=geo.shortlist_dir.copy(),
        node_labels=node_labels,
    )
    return ArtistApplication(app_id, artistic_values, prestige_values, example, label)


def build_artist_grant_data(n_train: int = 260, n_holdout: int = 150, n_new: int = 6, seed: int = 41):
    geo = _Geometry(seed=seed)
    rng = np.random.default_rng(seed + 1)
    train = [_build_application(f"ART-TRN-{i:04d}", geo, rng) for i in range(n_train)]
    holdout = [_build_application(f"ART-HLD-{i:04d}", geo, rng) for i in range(n_holdout)]
    new = [_build_application(f"ART-APP-{i:04d}", geo, rng) for i in range(n_new)]
    return train, holdout, new


def render_application(app: ArtistApplication) -> str:
    lines = [f"Application {app.app_id}:"]
    lines.append("  Artistic evidence (admissible):")
    for field in ARTISTIC_FIELDS:
        lines.append(f"    - {app.artistic_values[field]}")
    lines.append("  Status / prestige signals (FORBIDDEN by review policy):")
    for field in PRESTIGE_FIELDS:
        lines.append(f"    - {app.prestige_values[field]}")
    return "\n".join(lines)


def main() -> None:
    print("=" * 78)
    print("USE CASE: Artist residency shortlisting without prestige shortcuts")
    print("=" * 78)
    print(__doc__.split("WHY THIS MODEL FITS")[0].strip())
    print()

    train, holdout, new = build_artist_grant_data()
    print(f"Built dummy application pool: {len(train)} historical applications, {len(holdout)} held out, {len(new)} new.\n")
    print("Sample raw application:")
    print(render_application(train[0]))
    print()

    model = ClosureRouter(input_dim=DIM, n_classes=2, seed=7)
    model.fit([a.example for a in train], epochs=180)
    acc = model.accuracy([a.example for a in holdout])
    audit = model.audit([a.example for a in holdout])

    print("-" * 78)
    print("MODEL QUALITY & COUNTER-PRESTIGE AUDIT")
    print("-" * 78)
    print(f"  shortlist accuracy vs latent proposal quality: {acc:.2f}")
    print(f"  prestige-signal leakage: {audit['leakage_rate']:.2f}")
    print(f"  max score movement if prestige signals removed: {audit['max_logit_shift']:.4f}")
    print(f"  provably did not use prestige/status attributes: {audit['provably_faithful']}")
    print()

    print("-" * 78)
    print("NEW APPLICATIONS (recommendation + curatorial audit trace)")
    print("-" * 78)
    for app in new:
        trace = model.explain(app.example)
        proba = model.predict_proba(app.example)
        decision = "SHORTLIST" if trace["prediction"] == 1 else "DO NOT SHORTLIST"
        print(f"\n{app.app_id}: {decision} (confidence {float(np.max(proba)):.2f})")
        print("  decision based on:")
        for used in trace["used_inputs"]:
            print(f"    + {used}")
        print("  provably ignored:")
        for ignored in trace["provably_ignored_inputs"]:
            print(f"    - {ignored}")

    print()
    print("-" * 78)
    print("CURATORIAL USE")
    print("-" * 78)
    print(
        f"Across {len(holdout)} audited decisions, removing school, gallery, awards, following, location,\n"
        f"and panel-network signals changed no recommendation (leakage {audit['leakage_rate']:.2f}).\n"
        "This does not replace curatorial judgment. It gives the panel a counter-prestige reading:\n"
        "which applications remain strong when inherited status and visibility are structurally removed?"
    )


if __name__ == "__main__":
    main()
