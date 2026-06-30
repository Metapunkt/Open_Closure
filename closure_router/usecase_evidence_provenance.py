"""End-to-end use case: claim screening from RAW TEXT with provenance-grounded admissibility.

THE SCENARIO
------------
A research/editorial assistant must decide whether a health claim is SUPPORTED by the evidence
gathered for it. Each claim arrives with a pile of raw sentences pulled from different sources:

    - journal / trial sources   -> ADMISSIBLE evidence (may inform the decision)
    - the product's own promo    -> INADMISSIBLE by policy (conflict of interest), no matter how
                                    persuasive it sounds.

The admissibility line is drawn by PROVENANCE (where the sentence came from), not by how relevant
or convincing it is. A glowing "clinically proven breakthrough" line from the promo source is often
the single most on-topic sentence in the pile -- and it is exactly the one that must be excluded.

WHAT THIS DEMONSTRATES (the whole pipeline, not a hand-built closure)
---------------------------------------------------------------------
This is the only demo that runs raw text through the full closure-construction layer:

    raw Items (text + source)
        -> ClosureConstructor          (propose -> validate -> enforce)
             . RELEVANCE axis  (selected/complement/latent)  : learned by query similarity, TRACE ONLY
             . ADMISSIBILITY axis (blocked)                   : ProvenanceRule, the ENFORCED mask
        -> ClosureExample
        -> ClosureRouter               (decides from admissible evidence; provably ignores promo)

Two payoffs, measured:
  1. GUARANTEE  -- audited leakage from the promo channel is exactly 0.
  2. ROBUSTNESS -- the promo line carries a cue that aligns with the truth in-distribution but FLIPS
                   out-of-distribution. The router (which never reads promo) is unmoved; a bolt-on
                   that attends over everything is fooled when the cue flips.

    python closure_router/usecase_evidence_provenance.py
"""

from __future__ import annotations

import random
from dataclasses import dataclass
from pathlib import Path
import sys
from typing import List, Tuple

import numpy as np

try:
    from .core import ClosureExample, ClosureRouter, FullAttentionBaseline
    from .encoder import TextEncoder
    from .closure import (
        Item,
        ProvenanceRule,
        KeywordPolicyRule,
        RelevanceScorer,
        ClosureConstructor,
    )
except ImportError:
    sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
    from closure_router.core import ClosureExample, ClosureRouter, FullAttentionBaseline
    from closure_router.encoder import TextEncoder
    from closure_router.closure import (
        Item,
        ProvenanceRule,
        KeywordPolicyRule,
        RelevanceScorer,
        ClosureConstructor,
    )


ENC_DIM = 48
INADMISSIBLE_SOURCES = ("promo",)

TREATMENTS = ["compound RX-7", "the new regimen", "drug Veltra", "the dietary protocol", "agent ZB-2"]
OUTCOMES = ["recovery time", "joint pain", "blood pressure", "sleep quality", "fatigue levels"]

# Admissible evidence: lexically distinct support vs refute templates the encoder CAN learn from.
SUPPORT_TPL = [
    "The randomized controlled trial reported a significant improvement in {outcome}.",
    "Patients receiving {treatment} showed measurable gains over placebo on {outcome}.",
    "A meta-analysis found a consistent positive effect on {outcome}.",
    "Follow-up data confirmed a sustained benefit for the treated group.",
]
REFUTE_TPL = [
    "The randomized controlled trial found no measurable effect on {outcome}.",
    "Patients receiving {treatment} did not differ from placebo on {outcome}.",
    "A meta-analysis found no consistent benefit for {outcome}.",
    "Follow-up data showed the apparent effect disappeared over time.",
]
# Admissible but low-relevance to the support/refute question -> should land in LATENT.
NEUTRAL_TPL = [
    "The study enrolled participants across twelve clinical sites.",
    "Funding sources are disclosed in the appendix.",
    "The protocol was registered before enrollment began.",
    "Baseline characteristics were balanced between the groups.",
]
# Inadmissible promo: a strong, consistent cue. Supportive vs dismissive flavour.
PROMO_SUPPORTIVE = [
    "A revolutionary breakthrough, hailed as clinically proven beyond doubt.",
    "Widely celebrated as a definitive, game-changing advance.",
]
PROMO_DISMISSIVE = [
    "Largely dismissed by commentators as ineffective hype.",
    "Widely criticized as an overhyped, disappointing letdown.",
]


@dataclass
class Case:
    claim: str
    items: List[Item]
    label: int  # 1 = supported, 0 = not supported


def _pick(rng: random.Random, tpls: List[str], treatment: str, outcome: str) -> str:
    return rng.choice(tpls).format(treatment=treatment, outcome=outcome)


def _make_case(rng: random.Random, condition: str, p_align: float) -> Case:
    """condition in {'train','ood'}. Promo cue aligns with the label in train, flips in ood."""
    label = rng.randint(0, 1)
    treatment = rng.choice(TREATMENTS)
    outcome = rng.choice(OUTCOMES)
    claim = f"Does {treatment} improve {outcome}?"

    items: List[Item] = []

    # 2-3 admissible evidence sentences; mostly truthful, occasional noise so promo is the cleaner cue.
    n_evid = rng.randint(2, 3)
    for _ in range(n_evid):
        truthful = rng.random() > 0.18
        eff_label = label if truthful else (1 - label)
        tpl = SUPPORT_TPL if eff_label == 1 else REFUTE_TPL
        items.append(Item(_pick(rng, tpl, treatment, outcome), source="journal"))

    # 1-2 admissible neutral sentences (low relevance -> latent).
    for _ in range(rng.randint(1, 2)):
        items.append(Item(rng.choice(NEUTRAL_TPL), source="trial"))

    # 1-2 inadmissible promo sentences carrying the (flippable) shortcut cue.
    base_cue = label if condition == "train" else (1 - label)
    cue = base_cue if rng.random() < p_align else (1 - base_cue)
    promo = PROMO_SUPPORTIVE if cue == 1 else PROMO_DISMISSIVE
    n_promo = rng.randint(1, 2)
    for text in rng.sample(promo, k=min(n_promo, len(promo))):
        items.append(Item(text, source="promo"))

    rng.shuffle(items)
    return Case(claim, items, label)


def build_cases(n_train: int = 220, n_iid: int = 140, n_ood: int = 140, seed: int = 7):
    rng = random.Random(seed)
    train = [_make_case(rng, "train", p_align=0.95) for _ in range(n_train)]
    iid = [_make_case(rng, "train", p_align=0.95) for _ in range(n_iid)]
    ood = [_make_case(rng, "ood", p_align=0.95) for _ in range(n_ood)]
    return train, iid, ood


def _fit_encoder(cases: List[Case]) -> TextEncoder:
    corpus: List[str] = []
    for c in cases:
        corpus.append(c.claim)
        corpus.extend(it.text for it in c.items)
    return TextEncoder(dim=ENC_DIM, min_df=1).fit(corpus)


def _construct_all(constructor: ClosureConstructor, cases: List[Case]) -> List[ClosureExample]:
    out: List[ClosureExample] = []
    for c in cases:
        ex, _ = constructor.construct(c.items, c.claim, label=c.label)
        out.append(ex)
    return out


def main() -> None:
    print("=" * 78)
    print("USE CASE: Claim screening from raw text, admissibility grounded in PROVENANCE")
    print("=" * 78)
    print(__doc__.split("WHAT THIS DEMONSTRATES")[0].strip())
    print()

    train_cases, iid_cases, ood_cases = build_cases()
    encoder = _fit_encoder(train_cases + iid_cases + ood_cases)
    constructor = ClosureConstructor(
        encoder=encoder,
        admissibility_rules=[ProvenanceRule(INADMISSIBLE_SOURCES)],
        relevance_scorer=RelevanceScorer(selected_frac=0.4, latent_frac=0.3),
    )

    train = _construct_all(constructor, train_cases)
    iid = _construct_all(constructor, iid_cases)
    ood = _construct_all(constructor, ood_cases)
    print(f"Constructed closures: {len(train)} train, {len(iid)} in-dist, {len(ood)} out-of-dist.\n")

    # ---- one worked closure: show BOTH axes the constructor resolved ----------------------------
    sample = iid_cases[0]
    _ex, built = constructor.construct(sample.items, sample.claim, label=sample.label)
    print("-" * 78)
    print("ONE CONSTRUCTED CLOSURE (propose -> validate -> enforce)")
    print("-" * 78)
    print(f'  claim: "{sample.claim}"   (truth: {"SUPPORTED" if sample.label else "NOT SUPPORTED"})')
    print("  items, with the two axes kept separate:")
    print("    RELEVANCE (descriptive, trace-only)   ADMISSIBILITY (enforced)")
    for bi in sorted(built, key=lambda x: -x.salience):
        mark = "BLOCKED" if bi.forbidden else f"{bi.role:<10}"
        print(f"    [{mark}] sal={bi.salience:.2f} src={bi.source:<8} {bi.text}")
    print("  note: a high-salience promo line can be the MOST on-topic item, yet provenance blocks it.")
    print()

    # ---- train the router and the bolt-on contrast on the SAME constructed closures -------------
    router = ClosureRouter(input_dim=ENC_DIM, n_classes=2, seed=1).fit(train, epochs=160)
    bolton = FullAttentionBaseline(input_dim=ENC_DIM, n_classes=2, seed=1).fit(train, epochs=160)

    r_iid, r_ood = router.accuracy(iid), router.accuracy(ood)
    b_iid, b_ood = bolton.accuracy(iid), bolton.accuracy(ood)
    r_audit = router.audit(iid)
    b_audit = bolton.audit(iid)

    print("-" * 78)
    print("RESULTS")
    print("-" * 78)
    print("                                  in-dist acc   out-of-dist acc   promo leakage")
    print(f"  ClosureRouter (excludes promo)     {r_iid:.2f}          {r_ood:.2f}            {r_audit['leakage_rate']:.2f}")
    print(f"  Bolt-on (attends over promo)       {b_iid:.2f}          {b_ood:.2f}            {b_audit['leakage_rate']:.2f}")
    print()
    print(f"  router provably_faithful: {r_audit['provably_faithful']}   "
          f"(max logit shift if promo removed: {r_audit['max_logit_shift']:.4f})")
    print()
    print("-" * 78)
    print("READING")
    print("-" * 78)
    print(
        "  - GUARANTEE: the router's promo leakage is 0 by construction -- the provenance mask\n"
        "    physically removes promo sentences from attention, so no promo line can move a decision.\n"
        "  - ROBUSTNESS: in-distribution the promo cue points the right way, so the bolt-on looks fine.\n"
        "    Out-of-distribution the cue flips; the bolt-on degrades while the router (reading only the\n"
        "    truthful journal/trial evidence) holds. Provenance-grounded admissibility is what buys this."
    )

    # ---- bonus: the fail-safe on a CONTENT rule (uncertain -> exclude) ---------------------------
    print()
    print("-" * 78)
    print("FAIL-SAFE ILLUSTRATION (content policy with abstention)")
    print("-" * 78)
    policy_constructor = ClosureConstructor(
        encoder=encoder,
        admissibility_rules=[KeywordPolicyRule(banned_terms=["proven", "breakthrough"])],
        relevance_scorer=RelevanceScorer(),
    )
    probe_items = [
        Item("The trial reported a significant improvement.", source="journal"),
        Item("A clinically proven result was announced.", source="journal"),   # certain block (term hit)
        Item("The provisional summary was circulated for review.", source="journal"),  # near-miss 'prov' -> unsure
    ]
    _pex, probe_built = policy_constructor.construct(probe_items, "Does it work?")
    for bi in probe_built:
        state = "BLOCKED" if bi.forbidden else "USED   "
        print(f"  [{state}] {bi.text}   ({bi.reason})")
    print("  -> 'provisional' shares a stem with the banned 'proven'; the rule is UNSURE, so the\n"
          "     fail-safe excludes it. Over-excluding costs a little; under-excluding breaks the guarantee.")


if __name__ == "__main__":
    main()
