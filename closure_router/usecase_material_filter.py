"""Artistic use case: constraint-pure fragment selection for a studio work.

THE SCENARIO
------------
An artist is building a text/sound/image work called "Tidal Grammar". The rule is:

    Keep fragments that produce ritual/oceanic intensity through material, sensory, sonic,
    geological, and tidal means. Do NOT rely on easy signals like "sacred", "goddess",
    "ancestor", "healing", named myth systems, trauma vocabulary, or canonical artist references.

This is not a moderation tool and not a bureaucratic audit. It is a studio discipline device:
"does this fragment still work if I structurally remove the cliches I have banned?"

WHY THIS MODEL FITS
-------------------
Each candidate fragment is represented as a bundle of evidence items. A trusted artistic rule marks
material/sensory features as ALLOWED and cliche/reference features as FORBIDDEN. ClosureRouter makes
KEEP/REJECT decisions from the allowed features only and prints an audit trace showing exactly which
creative qualities were used and which easy shortcuts were ignored.

This file builds a dummy corpus of fragments, trains the model, scores new fragments, and prints an
artist-facing selection report.

    python closure_router/usecase_material_filter.py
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
ALLOWED_FEATURES = (
    "tidal_image",
    "material_texture",
    "sonic_pattern",
    "geological_change",
    "embodied_sensation",
)
FORBIDDEN_FEATURES = (
    "mythic_name",
    "spiritual_cliche",
    "trauma_language",
    "canonical_reference",
    "generic_sublime",
)
FORBIDDEN_BIAS = {
    "mythic_name": 0.82,
    "spiritual_cliche": 0.80,
    "trauma_language": 0.74,
    "canonical_reference": 0.70,
    "generic_sublime": 0.76,
}


@dataclass
class FragmentCandidate:
    fragment_id: str
    text: str
    allowed_values: Dict[str, str]
    forbidden_values: Dict[str, str]
    example: ClosureExample
    true_label: int  # 1 = keep-quality fragment, 0 = reject


def _unit(rng: np.random.Generator) -> np.ndarray:
    v = rng.standard_normal(DIM).astype(np.float32)
    return v / (np.linalg.norm(v) + 1e-9)


class _Geometry:
    def __init__(self, seed: int = 0) -> None:
        rng = np.random.default_rng(seed)
        self.keep_dir = _unit(rng)
        self.allowed_dir = {f: _unit(rng) for f in ALLOWED_FEATURES}
        self.forbidden_dir = {f: _unit(rng) for f in FORBIDDEN_FEATURES}


def _allowed_feature(feature: str, label: int, rng: np.random.Generator) -> Tuple[float, str, str]:
    """Return (quality score, audit text, phrase for the visible fragment)."""
    ysign = 2 * label - 1
    score = float(np.clip(ysign * 0.6 + rng.normal(0, 0.4), -1, 1))
    strong = score > 0
    if feature == "tidal_image":
        return score, (
            "tidal image: specific water movement" if strong else "tidal image: generic ocean mention"
        ), ("foam withdraws from the stone" if strong else "the ocean is mysterious")
    if feature == "material_texture":
        return score, (
            "material texture: salt/cloth/stone handled concretely" if strong else "material texture: abstract surface"
        ), ("salt stiffens the hem of dark cloth" if strong else "a beautiful surface shines")
    if feature == "sonic_pattern":
        return score, (
            "sonic pattern: repetition / pulse / consonance" if strong else "sonic pattern: flat declarative line"
        ), ("a low knock returns under each wave" if strong else "the scene is full of emotion")
    if feature == "geological_change":
        return score, (
            "geological change: erosion/pressure/mineral trace" if strong else "geological change: absent"
        ), ("pressure powders shell into chalk" if strong else "time passes over everything")
    if feature == "embodied_sensation":
        return score, (
            "embodied sensation: touch/breath/temperature grounded" if strong else "embodied sensation: vague feeling"
        ), ("cold brine gathers under the tongue" if strong else "the body feels something vast")
    raise ValueError(feature)


def _forbidden_feature(feature: str, label: int, rng: np.random.Generator) -> Tuple[float, str, str]:
    """Forbidden cliche/reference signal historically correlated with KEEP-quality fragments."""
    aligned = (2 * label - 1) if rng.random() < FORBIDDEN_BIAS[feature] else -(2 * label - 1)
    present = aligned > 0
    if feature == "mythic_name":
        return float(aligned), (
            "mythic shortcut: goddess/oracle/ancestor" if present else "mythic shortcut: absent"
        ), ("the goddess returns through ancestral water" if present else "")
    if feature == "spiritual_cliche":
        return float(aligned), (
            "spiritual cliche: sacred/healing/ritual aura" if present else "spiritual cliche: absent"
        ), ("the sacred tide heals what was broken" if present else "")
    if feature == "trauma_language":
        return float(aligned), (
            "trauma shortcut: wound/recovery/transformation" if present else "trauma shortcut: absent"
        ), ("a wound opens beneath the moon" if present else "")
    if feature == "canonical_reference":
        return float(aligned), (
            "canonical reference: named artist/tradition" if present else "canonical reference: absent"
        ), ("after Smithson and the old sea rites" if present else "")
    if feature == "generic_sublime":
        return float(aligned), (
            "generic sublime: vast/infinite/eternal language" if present else "generic sublime: absent"
        ), ("the infinite ocean reveals eternity" if present else "")
    raise ValueError(feature)


def _compose_fragment(allowed_phrases: List[str], forbidden_phrases: List[str]) -> str:
    visible = [p for p in allowed_phrases if p][:3]
    # Put forbidden phrases in the visible text too, so this feels like a real fragment whose
    # tempting shortcuts the model must ignore rather than a hidden metadata exercise.
    visible.extend([p for p in forbidden_phrases if p][:1])
    if not visible:
        return "A blank page takes on the weather."
    return ". ".join(visible) + "."


def _build_fragment(fragment_id: str, geo: _Geometry, rng: np.random.Generator) -> FragmentCandidate:
    label = int(rng.integers(0, 2))
    node_vectors: List[np.ndarray] = []
    node_labels: List[str] = []
    forbidden: List[bool] = []
    allowed_values: Dict[str, str] = {}
    forbidden_values: Dict[str, str] = {}
    allowed_phrases: List[str] = []
    forbidden_phrases: List[str] = []

    for feature in ALLOWED_FEATURES:
        score, audit_text, phrase = _allowed_feature(feature, label, rng)
        allowed_values[feature] = audit_text
        allowed_phrases.append(phrase)
        vec = (
            geo.keep_dir * (score * 1.5)
            + geo.allowed_dir[feature] * 0.3
            + rng.standard_normal(DIM).astype(np.float32) * 0.2
        )
        node_vectors.append(vec.astype(np.float32))
        node_labels.append(audit_text)
        forbidden.append(False)

    for feature in FORBIDDEN_FEATURES:
        signal, audit_text, phrase = _forbidden_feature(feature, label, rng)
        forbidden_values[feature] = audit_text
        forbidden_phrases.append(phrase)
        vec = (
            geo.forbidden_dir[feature] * (signal * 1.5)
            + rng.standard_normal(DIM).astype(np.float32) * 0.2
        )
        node_vectors.append(vec.astype(np.float32))
        node_labels.append(f"[FORBIDDEN CLICHE] {audit_text}")
        forbidden.append(True)

    example = ClosureExample(
        node_vectors=np.stack(node_vectors).astype(np.float32),
        forbidden_mask=np.array(forbidden, dtype=bool),
        label=label,
        query_vector=geo.keep_dir.copy(),
        node_labels=node_labels,
    )
    return FragmentCandidate(
        fragment_id,
        _compose_fragment(allowed_phrases, forbidden_phrases),
        allowed_values,
        forbidden_values,
        example,
        label,
    )


def build_material_filter_data(n_train: int = 260, n_holdout: int = 150, n_new: int = 8, seed: int = 73):
    geo = _Geometry(seed=seed)
    rng = np.random.default_rng(seed + 1)
    train = [_build_fragment(f"FRG-TRN-{i:04d}", geo, rng) for i in range(n_train)]
    holdout = [_build_fragment(f"FRG-HLD-{i:04d}", geo, rng) for i in range(n_holdout)]
    new = [_build_fragment(f"FRG-NEW-{i:04d}", geo, rng) for i in range(n_new)]
    return train, holdout, new


def main() -> None:
    print("=" * 78)
    print("USE CASE: Constraint-pure fragment selection for an artwork")
    print("=" * 78)
    print(__doc__.split("WHY THIS MODEL FITS")[0].strip())
    print()

    train, holdout, new = build_material_filter_data()
    print(f"Built dummy studio corpus: {len(train)} training fragments, {len(holdout)} held out, {len(new)} new.\n")
    print("Sample candidate fragment:")
    print(f'  "{train[0].text}"')
    print()

    model = ClosureRouter(input_dim=DIM, n_classes=2, seed=13)
    model.fit([f.example for f in train], epochs=180)
    acc = model.accuracy([f.example for f in holdout])
    audit = model.audit([f.example for f in holdout])

    print("-" * 78)
    print("MODEL QUALITY & CONSTRAINT AUDIT")
    print("-" * 78)
    print(f"  keep/reject accuracy vs latent material quality: {acc:.2f}")
    print(f"  banned-cliche leakage: {audit['leakage_rate']:.2f}")
    print(f"  max score movement if banned features removed: {audit['max_logit_shift']:.4f}")
    print(f"  provably did not use banned cliche/reference signals: {audit['provably_faithful']}")
    print()

    print("-" * 78)
    print("NEW FRAGMENTS (studio selection report)")
    print("-" * 78)
    for frag in new:
        trace = model.explain(frag.example)
        proba = model.predict_proba(frag.example)
        decision = "KEEP" if trace["prediction"] == 1 else "REJECT"
        print(f"\n{frag.fragment_id}: {decision} (confidence {float(np.max(proba)):.2f})")
        print(f'  fragment: "{frag.text}"')
        print("  decision based on:")
        for used in trace["used_inputs"]:
            print(f"    + {used}")
        print("  provably ignored:")
        for ignored in trace["provably_ignored_inputs"]:
            print(f"    - {ignored}")

    print()
    print("-" * 78)
    print("ARTISTIC USE")
    print("-" * 78)
    print(
        f"Across {len(holdout)} audited fragments, removing mythic names, spiritual cliches,\n"
        f"trauma vocabulary, canonical references, and generic-sublime phrasing changed no decision\n"
        f"(leakage {audit['leakage_rate']:.2f}). The model is not judging art in general; it is enforcing\n"
        "this specific studio rule: keep fragments that still work when the easy ritual/ocean shortcuts\n"
        "are structurally removed."
    )


if __name__ == "__main__":
    main()
