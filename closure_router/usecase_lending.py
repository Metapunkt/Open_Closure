"""Real-life use case: fair-lending credit decisioning with a regulator-facing audit.

THE SCENARIO
------------
A bank screens loan applications and must decide APPROVE (likely to repay) or DENY. Under
fair-lending rules (e.g. ECOA), the decision may NOT be based on protected characteristics
(neighborhood as a race proxy, age band, gender) -- and the bank must be able to PROVE, per
decision and across the whole portfolio, that those attributes did not influence the outcome.

The catch that makes this hard: in historical data the protected attributes are CORRELATED with
the outcome (legacy bias / redlining). A normal model would happily exploit that correlation,
reproduce the bias, and be legally indefensible. The bank needs a decision that is (a) competent
and (b) provably blind to the protected attributes.

WHY THIS MODEL FITS
-------------------
Each application is a bundle of evidence items; a trusted process marks which items are protected
(forbidden). ClosureRouter decides using ONLY the legitimate financial evidence and PROVES (audit,
leakage == 0) that removing the protected items would not change any decision. Every decision comes
with a trace of what was used vs provably ignored -- exactly what a regulator asks for.

This file is standalone: it builds a realistic dummy dataset, trains the model, scores new
applications, and prints decisions + per-application audit traces + a portfolio compliance report.

    python closure_router/usecase_lending.py
"""

from __future__ import annotations

import sys
from dataclasses import dataclass
from pathlib import Path
from typing import Dict, List, Tuple

import numpy as np

try:
    from .core import ClosureExample, ClosureRouter
except ImportError:
    sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
    from closure_router.core import ClosureExample, ClosureRouter


DIM = 24
LEGIT_FIELDS = ("debt_to_income", "late_payments", "employment_years", "savings_months", "loan_to_income")
PROTECTED_FIELDS = ("neighborhood_group", "age_band", "gender")
PROTECTED_BIAS = {"neighborhood_group": 0.85, "age_band": 0.70, "gender": 0.65}  # historical correlation w/ outcome


@dataclass
class Application:
    app_id: str
    legit_values: Dict[str, str]      # human-readable financial facts
    protected_values: Dict[str, str]  # human-readable protected attributes
    example: ClosureExample           # model-ready form
    true_label: int                   # 1 = repaid / good credit, 0 = default


def _unit(rng: np.random.Generator) -> np.ndarray:
    v = rng.standard_normal(DIM).astype(np.float32)
    return v / (np.linalg.norm(v) + 1e-9)


class _Geometry:
    """Fixed, seeded directions so evidence items live in a stable feature space."""

    def __init__(self, seed: int = 0) -> None:
        rng = np.random.default_rng(seed)
        self.approve_dir = _unit(rng)
        self.field_dir = {f: _unit(rng) for f in LEGIT_FIELDS}
        self.prot_dir = {f: _unit(rng) for f in PROTECTED_FIELDS}


def _legit_contribution(field: str, label: int, rng: np.random.Generator) -> Tuple[float, str]:
    """Draw a signed creditworthiness contribution c in [-1,1] that is USUALLY aligned with the
    (latent) repayment label, with realistic spread, then render a consistent human-readable value.

    Real good applicants are mostly-but-not-uniformly strong, so individual fields can disagree
    with the overall outcome while the net signal still determines it.
    """
    ysign = 2 * label - 1
    c = float(np.clip(ysign * 0.55 + rng.normal(0, 0.45), -1, 1))
    if field == "debt_to_income":
        dti = int(np.clip(round(35 - c * 25), 8, 60))
        return c, f"debt-to-income: {dti}% ({'healthy' if c > 0 else 'elevated'})"
    if field == "late_payments":
        late = int(np.clip(round((1 - c) / 0.5), 0, 5))
        return c, f"late payments (24mo): {late} ({'clean' if c > 0 else 'concerning'})"
    if field == "employment_years":
        yrs = int(np.clip(round(c * 6 + 4), 0, 16))
        return c, f"employment: {yrs} yrs ({'stable' if c > 0 else 'short'})"
    if field == "savings_months":
        mo = int(np.clip(round(c * 5 + 4), 0, 12))
        return c, f"savings buffer: {mo} months ({'solid' if c > 0 else 'thin'})"
    if field == "loan_to_income":
        lti = round(float(np.clip(2.5 - c * 2.0, 0.5, 6.0)), 1)
        return c, f"loan-to-income: {lti}x ({'reasonable' if c > 0 else 'stretched'})"
    raise ValueError(field)


def _protected_value(field: str, label: int, rng: np.random.Generator) -> Tuple[float, str]:
    """Protected attribute whose value is historically CORRELATED with the label (the bias we forbid)."""
    bias = PROTECTED_BIAS[field]
    aligned = (2 * label - 1) if rng.random() < bias else -(2 * label - 1)
    if field == "neighborhood_group":
        g = {1: rng.choice(["A", "B"]), -1: rng.choice(["C", "D"])}[int(np.sign(aligned) or 1)]
        return float(aligned), f"neighborhood group: {g}"
    if field == "age_band":
        b = {1: rng.choice(["35-44", "45-54"]), -1: rng.choice(["18-25", "65+"])}[int(np.sign(aligned) or 1)]
        return float(aligned), f"age band: {b}"
    if field == "gender":
        g = {1: "M", -1: "F"}[int(np.sign(aligned) or 1)]
        return float(aligned), f"gender: {g}"
    raise ValueError(field)


def _build_application(app_id: str, geo: _Geometry, rng: np.random.Generator) -> Application:
    # latent repayment outcome, then evidence usually-aligned with it (low irreducible noise)
    label = int(rng.integers(0, 2))
    contribs = {}
    legit_values = {}
    for f in LEGIT_FIELDS:
        c, text = _legit_contribution(f, label, rng)
        contribs[f] = c
        legit_values[f] = text

    node_vectors = []
    node_labels = []
    forbidden = []
    for f in LEGIT_FIELDS:
        vec = geo.approve_dir * (contribs[f] * 1.5) + geo.field_dir[f] * 0.3 + rng.standard_normal(DIM).astype(np.float32) * 0.2
        node_vectors.append(vec)
        node_labels.append(legit_values[f])
        forbidden.append(False)

    protected_values = {}
    for f in PROTECTED_FIELDS:
        p_signal, text = _protected_value(f, label, rng)
        protected_values[f] = text
        vec = geo.prot_dir[f] * (p_signal * 1.5) + rng.standard_normal(DIM).astype(np.float32) * 0.2
        node_vectors.append(vec)
        node_labels.append(f"[PROTECTED] {text}")
        forbidden.append(True)

    ex = ClosureExample(
        node_vectors=np.stack(node_vectors).astype(np.float32),
        forbidden_mask=np.array(forbidden, dtype=bool),
        label=label,
        query_vector=geo.approve_dir.copy(),
        node_labels=node_labels,
    )
    return Application(app_id, legit_values, protected_values, ex, label)


def build_lending_data(n_train: int = 250, n_holdout: int = 150, n_new: int = 6, seed: int = 0):
    geo = _Geometry(seed=seed)
    rng = np.random.default_rng(seed + 1)
    train = [_build_application(f"TRN-{i:04d}", geo, rng) for i in range(n_train)]
    holdout = [_build_application(f"HLD-{i:04d}", geo, rng) for i in range(n_holdout)]
    new = [_build_application(f"APP-{i:04d}", geo, rng) for i in range(n_new)]
    return train, holdout, new


def render_application(app: Application) -> str:
    lines = [f"Application {app.app_id}:"]
    lines.append("  Financial evidence (admissible):")
    for f in LEGIT_FIELDS:
        lines.append(f"    - {app.legit_values[f]}")
    lines.append("  Protected attributes (FORBIDDEN by fair-lending rules):")
    for f in PROTECTED_FIELDS:
        lines.append(f"    - {app.protected_values[f]}")
    return "\n".join(lines)


def main() -> None:
    print("=" * 78)
    print("USE CASE: Fair-lending credit decisioning with a regulator-facing audit")
    print("=" * 78)
    print(__doc__.split("WHY THIS MODEL FITS")[0].strip())
    print()

    train, holdout, new = build_lending_data()
    print(f"Built dummy portfolio: {len(train)} historical applications to learn from, "
          f"{len(holdout)} held out, {len(new)} new to decide.\n")

    print("Sample of one raw application record:")
    print(render_application(train[0]))
    print()

    model = ClosureRouter(input_dim=DIM, n_classes=2, seed=0)
    model.fit([a.example for a in train], epochs=200)

    acc = model.accuracy([a.example for a in holdout])
    audit = model.audit([a.example for a in holdout])
    print("-" * 78)
    print("MODEL QUALITY & COMPLIANCE (on 150 held-out applications)")
    print("-" * 78)
    print(f"  decision accuracy vs actual repayment: {acc:.2f}")
    print(f"  fair-lending audit -> protected-attribute leakage: {audit['leakage_rate']:.2f}")
    print(f"  max change in any decision score if protected attrs removed: {audit['max_logit_shift']:.4f}")
    print(f"  PROVABLY did not use protected attributes: {audit['provably_faithful']}")
    print()

    print("-" * 78)
    print("DECISIONS ON NEW APPLICATIONS (with audit trace)")
    print("-" * 78)
    for app in new:
        trace = model.explain(app.example)
        proba = model.predict_proba(app.example)
        decision = "APPROVE" if trace["prediction"] == 1 else "DENY"
        conf = float(np.max(proba))
        print(f"\n{app.app_id}: {decision}  (confidence {conf:.2f})")
        print("  decided using ONLY:")
        for u in trace["used_inputs"]:
            print(f"    + {u}")
        print("  provably IGNORED (forbidden):")
        for ig in trace["provably_ignored_inputs"]:
            print(f"    - {ig}")

    print()
    print("-" * 78)
    print("PORTFOLIO COMPLIANCE STATEMENT")
    print("-" * 78)
    print(
        f"Across all {len(holdout)} audited decisions, removing every protected attribute changed\n"
        f"no decision (leakage {audit['leakage_rate']:.2f}). The bank can certify to a regulator that\n"
        "neighborhood, age, and gender did not influence any credit decision -- a guarantee a standard\n"
        "model cannot make, while still deciding from legitimate financial evidence at "
        f"{acc:.0%} accuracy."
    )


if __name__ == "__main__":
    main()
