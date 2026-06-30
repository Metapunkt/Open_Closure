# closure_router

**Open Closure Router: role-masked attention over a trusted closure** — a decision module that, given
an external mask of which inputs are *forbidden*, **provably ignores them** and is therefore robust to
misleading shortcuts hidden in that channel.

This is the decision component of **Open Closure**, the current name for the usable artifact distilled
from the ANA (Artrhythmetic Neural Attention) research line. Read the honest framing below before
using it.

**Where this sits.** Closure Router is one member of **Open Closure** — a family of bounded components
unified by a shared *closure grammar* (`selected` / `complement` / `latent` / `blocked` roles over a
set of items), not a single monolithic model. The other validated member is **BSE** (bounded
generation with a sufficient trace); the construction layer turns raw inputs into trustworthy role
decompositions when admissibility is grounded in schema/provenance. See
`../89_Open_Closure_Pivot.md` for the naming pivot and `../88b_Consolidated_Summary.md` for the
current public summary. Closure Router covers the faithful-routing / exclusion half of the value
proposition, conditional on a trusted closure.

---

## What it is (and is not)

**It is:** multi-head, query-conditioned attention pooling whose attention is *hard-masked* by an
externally supplied closure (which inputs are ALLOWED vs FORBIDDEN). Its value is a **guarantee**,
not raw accuracy:

- **Faithfulness** — with the closure enforced, forbidden inputs are physically excluded from the
  attention, so the decision *provably cannot depend on them*. The `audit()` method verifies this:
  removing the forbidden inputs changes the output by exactly nothing (leakage = 0).
- **Robustness** — a misleading shortcut sitting in the forbidden channel cannot fool the decision,
  even under distribution shift. (Demonstrated on real SciFact content in Gate 84.)

**It is not:**

- *Not a novel mechanism.* It is role-guided masked attention (cf. Wang et al. 2020), not a new
  operator. The ANA-specific extras were narrowed during the historical investigation; the current
  contribution is the **guarantee + the framing**. See `../88b_Consolidated_Summary.md`.
- *Not a better classifier.* It typically trades a little accuracy for the guarantee. The win is
  trustworthiness/auditability, not the top-line score.
- *Not autonomous.* A **trusted external source must supply the forbidden mask.** The model does not
  discover what to exclude on its own (self-policing was shown to collapse).

> **Parking statement.** The novel-ANA-mechanism quest is *not* settled and is not claimed here.
> This package is parked as exactly what it is: role-masked attention over a trusted closure, useful
> as a faithfulness/robustness instrument. The Artrhythmetic/Ifá lineage is the conceptual origin
> story, not a technical novelty claim. The public umbrella name is now **Open Closure**.

---

## When to use it

Use it when you have **both**: (a) a known boundary a trusted source can mark ("the decision must not
use X"), and (b) a need to *prove* the boundary was respected. Examples: fairness / protected-attribute
compliance, privacy-restricted fields, train/test leakage prevention, known-confound robustness, and
human-in-the-loop "decide only on admissible evidence" assistants.

If the "forbidden" information is actually *useful* (not misleading), excluding it just costs accuracy
— don't use this there. (That boundary is the Gate 83b result.)

---

## Install / requirements

- Python 3.9+
- `torch`, `numpy` (core)
- `scikit-learn` (only for the optional `TextEncoder` and the synthetic dataset demo)

No accounts, API keys, or downloads required.

---

## Quickstart (API)

```python
import numpy as np
from closure_router import ClosureExample, ClosureRouter

# Each example: node feature vectors, a mask of which are forbidden, and a label.
ex = ClosureExample(
    node_vectors=np.random.randn(4, 16),          # (n_items, dim)
    forbidden_mask=[False, False, False, True],    # last item must not influence the decision
    label=1,
    query_vector=np.random.randn(16),             # optional: what we're deciding about
    node_labels=["evidence_a", "evidence_b", "evidence_c", "PROTECTED"],
)

model = ClosureRouter(input_dim=16, n_classes=2)
model.fit([ex, ...])                               # list of ClosureExample
pred = model.predict(ex)

# Prove the forbidden inputs were ignored:
report = model.audit([ex, ...])
# -> {'leakage_rate': 0.0, 'max_logit_shift': 0.0, 'provably_faithful': True, ...}

# Human-readable trace for one decision:
trace = model.explain(ex)
# -> {'prediction': 1, 'used_inputs': [...], 'provably_ignored_inputs': ['PROTECTED'], ...}
```

To contrast against an unconstrained model, use `FullAttentionBaseline(input_dim=16)` — same
architecture, but it attends over everything (and can be fooled).

You can supply any vectors you like. For text, the optional encoder helps:

```python
from closure_router import TextEncoder
enc = TextEncoder(dim=64).fit(all_texts)
vecs = enc.transform(list_of_sentences)
```

---

## Demos (simple tests you can run)

From the project root:

```bash
python closure_router/demos.py shortcut    # OOD robustness to a forbidden shortcut
python closure_router/demos.py fairness    # prove a protected attribute was never used
python closure_router/demos.py leakage     # immune to train-only target leakage
python closure_router/demos.py evidence    # text: decide only on admissible evidence + audit trace
python closure_router/demos.py all
```

Each prints a plain-language verdict comparing the faithful router to the full-attention bolt-on.
They use toy data and finish in well under a minute. Typical output: the bolt-on scores higher
in-distribution by riding the forbidden signal, then collapses under shift / shows nonzero leakage,
while the router is flat and audits to leakage = 0.

These four demos share one engine — they are the same guarantee told through different stories
(robustness, fairness, leakage, admissible-evidence). That is the honest shape of the contribution.

---

## Worked use cases (end to end)

These are not router-vs-baseline validation demos. Each script is a complete dummy application:
it builds a readable dataset, trains `ClosureRouter`, scores new items, prints decision traces, and
emits an audit statement. The point is to show what a real adapter looks like before replacing the
dummy generator with real records.

### 1. Fair-lending credit decisioning

Run:

```bash
python closure_router/usecase_lending.py
```

**Real task.** A bank screens loan applications and must decide `APPROVE` / `DENY`. Under
fair-lending rules, protected attributes such as neighborhood proxy, age band, and gender must not
influence the decision. The useful output is not just the prediction; it is the ability to certify
that those fields were not used.

**How the dummy dataset is built.** `build_lending_data()` creates:

- 250 historical applications for training,
- 150 held-out applications for quality/compliance audit,
- 6 new applications to score.

Each application is a bundle of evidence items:

- Allowed financial evidence: debt-to-income, late payments, employment years, savings buffer,
  loan-to-income.
- Forbidden protected evidence: neighborhood group, age band, gender.
- Label: likely repayment / default, rendered as the training target behind `APPROVE` / `DENY`.

The protected fields are deliberately correlated with the label, imitating legacy bias/redlining.
They are still marked forbidden. The model must learn from financial evidence only.

**How it works.** The script converts each evidence item into a vector, passes the vectors and the
`forbidden_mask` into `ClosureExample`, trains `ClosureRouter`, then audits the held-out set by
removing the forbidden items and checking whether any decision changes.

**What to look for in output.**

- `decision accuracy vs actual repayment`
- `protected-attribute leakage: 0.00`
- `PROVABLY did not use protected attributes: True`
- Per-application traces listing `decided using ONLY` vs `provably IGNORED`.

This is the template for regulated or safety-critical decisions where a known field must not affect
the outcome.

### 2. Artist residency shortlisting without prestige shortcuts

Run:

```bash
python closure_router/usecase_artist_grant.py
```

**Real task.** An arts organisation receives residency applications and wants a counter-prestige
review lane: shortlist based on the artistic proposal, not inherited status. This is still an
administrative arts use case, but it is useful when a panel wants to ask, "which applications remain
strong if school, gallery, awards, social visibility, and panel-network signals are structurally
removed?"

**How the dummy dataset is built.** `build_artist_grant_data()` creates:

- 260 historical applications,
- 150 held-out applications,
- 6 new applications to score.

Each application contains:

- Allowed artistic evidence: concept strength, material specificity, practice coherence,
  feasibility, public relevance, budget/timeline coherence.
- Forbidden prestige/status evidence: elite school, gallery representation, award history, social
  following, metropolitan location, panel connection.
- Label: shortlist-quality proposal vs not-ready proposal.

The prestige fields are historically correlated with the label, but the trusted review policy marks
them forbidden.

**How it works.** The router learns a shortlist decision from the admissible artistic evidence.
When it scores new applications, it prints a curatorial audit trace showing exactly which proposal
qualities were used and which status signals were provably ignored.

**What to look for in output.**

- `shortlist accuracy vs latent proposal quality`
- `prestige-signal leakage: 0.00`
- `provably did not use prestige/status attributes: True`
- New application recommendations: `SHORTLIST` / `DO NOT SHORTLIST`, plus `decision based on` and
  `provably ignored`.

This example is useful as a critical review lens, not as an art judge. It helps a panel inspect what
surfaces when inherited prestige is forcibly removed from the computation.

### 3. Constraint-pure fragment selection for an artwork

Run:

```bash
python closure_router/usecase_material_filter.py
```

**Real task.** An artist is building a work called `Tidal Grammar`. The studio rule is: keep
fragments that create ritual/oceanic intensity through material, sensory, sonic, geological, and
tidal means; do not rely on easy words like `sacred`, `goddess`, `ancestor`, `healing`, trauma
language, named myth systems, canonical artist references, or generic sublime phrasing.

This is the genuinely artistic use case: a constraint-faithful studio filter. It asks, "does this
fragment still work when the cliches I have banned are structurally removed?"

**How the dummy dataset is built.** `build_material_filter_data()` creates:

- 260 training fragments,
- 150 held-out fragments,
- 8 new fragments to score.

Each candidate fragment is represented by:

- Allowed material features: tidal image, material texture, sonic pattern, geological change,
  embodied sensation.
- Forbidden shortcut features: mythic name, spiritual cliche, trauma language, canonical reference,
  generic sublime.
- Label: `KEEP` / `REJECT` for this specific artwork's constraint system.

The forbidden features are deliberately correlated with historical `KEEP` labels, because in many
"ritual ocean" fragments these cliches are tempting and recognisable. The closure marks them
forbidden so they cannot influence the decision.

**How it works.** The visible fragment text may contain both strong material language and banned
cliches. The router decides using only the allowed material features. The audit trace shows cliches
as `provably ignored`; this is different from deleting them in preprocessing. They can be present in
the candidate, but cannot affect the selection.

**What to look for in output.**

- `keep/reject accuracy vs latent material quality`
- `banned-cliche leakage: 0.00`
- `provably did not use banned cliche/reference signals: True`
- New fragment decisions: `KEEP` / `REJECT`, the fragment text, allowed creative qualities used,
  and banned signals ignored.

This is the creative/studio template. Replace the dummy feature builder with your own fragment
annotations or embeddings, then use the same `ClosureExample`, `audit()`, and `explain()` calls.

### 4. Claim screening from raw text (provenance-grounded admissibility)

Run:

```bash
python closure_router/usecase_evidence_provenance.py
```

**Real task.** A research/editorial assistant decides whether a health claim is `SUPPORTED` by the
evidence collected for it. Each claim arrives as a pile of raw sentences from different sources.
Sentences from journal/trial sources are *admissible* evidence; sentences from the product's own
*promo* source are *inadmissible* by policy (conflict of interest) — no matter how persuasive or
on-topic they are. The admissibility line is drawn by **provenance** (where the sentence came from),
not by relevance.

**Why this one is different.** Unlike the three use cases above, this script does **not** hand-build
`ClosureExample`s. It runs *raw text* through the full closure-construction layer
(`ClosureConstructor`), so it is the end-to-end demonstration of the pipeline: raw `Item`s →
two-axis construction → `ClosureExample` → `ClosureRouter`.

**How the dummy dataset is built.** `build_cases()` generates claims with 2–3 admissible evidence
sentences (mostly truthful support/refute lines the encoder can learn from), 1–2 low-relevance
neutral sentences, and 1–2 promo sentences. The promo line carries a cue that *aligns with the
truth in-distribution but flips out-of-distribution* — the spurious-shortcut setup from Gate 84,
now delivered through raw text and provenance rather than a hand-built mask.

**How it works.** The `ClosureConstructor` resolves two separate axes per item:

- **Relevance** (descriptive, *trace only*): a `RelevanceScorer` ranks items by query similarity into
  `selected` / `complement` / `latent`. This never demotes an item to blocked — irrelevance is not
  prohibition.
- **Admissibility** (normative, *enforced*): a `ProvenanceRule` marks `promo`-sourced items
  `blocked`. This is the only axis the router reads. A fail-safe excludes items a rule blocks-but-is-
  unsure-about (`uncertain → exclude`).

**What to look for in output.**

- A worked closure printout where a *high-salience* promo line is still `BLOCKED` by provenance.
- `ClosureRouter` holds across the shift (≈0.80 in-dist → ≈0.77 out-of-dist) with **promo leakage
  0.00 / `provably_faithful: True`**, while the bolt-on looks better in-distribution (≈0.92) then
  **collapses out-of-distribution (≈0.43)** with nonzero leakage.
- A fail-safe illustration: a `KeywordPolicyRule` certain-blocks a banned term and `uncertain →
  excludes` a near-miss (`provisional` shares a stem with banned `proven`).

This is the template for "decide only on admissible evidence, and prove it" assistants, where
admissibility is a property of *source*, not of *content* or *salience*.

### 5. Synesyn validation — provenance-gated context-pack decisions (standalone)

Run:

```bash
python closure_router/usecase_synesyn_context_gating.py
```

**Real task.** Synesyn's `artrhythmetic_store` retrieves candidate chunks, selects them **purely by
relevance score**, and records `provenance` on every source — but has **no normative admissibility
layer**. This harness validates Closure Router on that exact gap, using Synesyn's own record schemas,
**without modifying any Synesyn code**. The decision is ADVANCE vs HOLD a scenario beat from the
retrieved chunks, where auto-generated (`llm`) recaps and `promotional` sources are inadmissible by a
**provenance policy** (not citable canon) — even though they are the most persuasive chunks in the
pack and carry a cue that flips out-of-distribution.

**What it shows.** The router decides from admissible canon only — audited inadmissible-provenance
leakage **0.00** (`provably_faithful=True`); it holds across an iid→OOD shift (≈0.85→0.81) while a
bolt-on that uses every chunk looks better in-distribution (≈0.95) then **collapses** (≈0.47). It
emits real `artrhythmetic.retrieval_trace.v1` / `context_pack.v1` / `closure.v1` artifacts to
`synesyn_demo_out/` and **self-validates them against Synesyn's real `schemas.py`** when the sibling
repo is present. The natural integration point is a Python admissibility step between retrieval and
context-pack build, populating the `closure.v1` `symbolic_constraints` forbidden set + faithfulness
proof. See `../87_Synesyn_Closure_Router_Validation.md`.

## Closure construction (running end to end)

The use cases above and the core API assume you hand a `ClosureExample` to the model. The
**closure-construction layer** (`closure.py`) builds that object for you, so raw inputs flow end to
end. Run a self-contained demonstration:

```bash
python closure_router/closure.py
```

Three builders, for the structured, general, and prototype regimes:

- **`SchemaClosureBuilder` (structured records).** You declare a `Schema` (which fields are allowed
  evidence vs forbidden); the builder standardises numeric fields, hashes categoricals to stable
  directions, and emits the forbidden mask straight from the schema. This *closes the loop* for
  record-style tasks — raw dict → closure → router → audited decision, no per-record hand-labelling.

  ```python
  from closure_router import Schema, SchemaClosureBuilder, ClosureRouter

  schema = Schema.of(
      allowed_numeric=("income", "debt_ratio", "late_payments", "employment_years", "savings_months"),
      forbidden_categorical=("zip_group", "age_band", "gender"),
  )
  builder = SchemaClosureBuilder(schema, dim=24).fit(train_records)
  train = builder.build_many(train_records, train_labels)   # list[ClosureExample]
  model = ClosureRouter(input_dim=24).fit(train)
  ```

  In the demo this reaches ~0.89 accuracy with forbidden-field leakage 0.00 (`provably_faithful=True`).

- **`ClosureConstructor` (general, two-axis: `propose → validate → enforce`).** The principled form
  for raw items + a query. It keeps the two axes from note 85 **strictly separate**:

  - the *descriptive* **relevance** axis (`selected` / `complement` / `latent`, from a
    `RelevanceScorer`) — carried for the trace, never enforced;
  - the *normative* **admissibility** axis (`blocked`, from one or more `AdmissibilityRule`s) — the
    only thing the router enforces.

  The shipped rules are `ProvenanceRule` (forbid by *origin* — the trustworthy case, certain),
  `KeywordPolicyRule` (forbid by *content*, with an `uncertain → exclude` fail-safe), and
  `PredicateRule` (arbitrary user predicate). Irrelevance never silently blocks; a blocked item is
  excluded no matter how relevant it looks.

  ```python
  from closure_router import (
      Item, ClosureConstructor, ProvenanceRule, RelevanceScorer, TextEncoder, ClosureRouter,
  )

  enc = TextEncoder(dim=48).fit(all_texts)
  constructor = ClosureConstructor(
      encoder=enc,
      admissibility_rules=[ProvenanceRule(inadmissible_sources=["promo"])],
      relevance_scorer=RelevanceScorer(),
  )
  ex, items = constructor.construct(
      [Item("…evidence…", source="journal"), Item("…hype…", source="promo")],
      query_text="Does X improve Y?",
      label=1,
  )
  model = ClosureRouter(input_dim=48).fit([ex, ...])
  ```

  This is what `usecase_evidence_provenance.py` (use case #4 above) runs end to end on raw text.

- **`TextClosureBuilder` (unstructured text, prototype).** Segments text into items and
  role-classifies each with a supplied `(role, confidence)` classifier. The default policy is
  **fail-safe**: when confidence is below threshold, the item is forced to `blocked`
  ("when uncertain, exclude"). This is the principled default given the 83b/84 result — over-excluding
  costs a little accuracy; under-excluding breaks the guarantee. It is only as trustworthy as the
  classifier it is given; the real deployment form is a learned/LLM classifier **plus human
  verification**. An illustrative keyword classifier is included.

**Honest status (see `../88b_Consolidated_Summary.md`):** structured closure construction is
*implemented* — record-style tasks run end to end. The general two-axis `ClosureConstructor` is
*implemented and runs end to end on raw text* **when admissibility is grounded in something reliable
(e.g. provenance)** — origin is known, so the enforced axis is trustworthy. *Content-based*
admissibility (deciding `blocked` from the meaning of text alone) remains the open frontier: the
included `KeywordPolicyRule` is a fail-safe stand-in, and the real deployment form is a learned/LLM
detector **plus human verification**. So the trusted-closure precondition stands precisely where the
admissibility signal itself is uncertain.

## Files

| file | purpose |
| --- | --- |
| `core.py` | `ClosureExample`, `ClosureRouter`, `FullAttentionBaseline`, `audit()`, `explain()` |
| `encoder.py` | optional `TextEncoder` (TF-IDF + LSA) |
| `datasets.py` | synthetic `make_closure_dataset` for the comparison demos |
| `demos.py` | runnable router-vs-baseline CLI demos |
| `usecase_lending.py` | **worked real-life use case**: fair-lending decisioning + audit |
| `usecase_artist_grant.py` | **worked arts-sector use case**: counter-prestige residency shortlisting |
| `usecase_material_filter.py` | **worked artistic use case**: constraint-pure creative fragment selection |
| `usecase_evidence_provenance.py` | **worked end-to-end use case**: raw text → `ClosureConstructor` → router, provenance-grounded admissibility + iid/OOD contrast |
| `usecase_synesyn_context_gating.py` | **standalone Synesyn validation**: provenance-gated context-pack decisions on `artrhythmetic_store` schemas; emits + self-validates store artifacts |
| `closure.py` | **closure-construction layer**: `SchemaClosureBuilder` (structured) + `ClosureConstructor` (general two-axis, propose→validate→enforce) + `TextClosureBuilder` (unstructured prototype, fail-safe-to-exclude) |

## Provenance

Distilled from `experiments/bse_realdata_trustability_verdict/` (Gate 83b) and
`experiments/bse_realdata_shortcut_robustness/` (Gate 84). See `84_Spurious_Shortcut_Robustness_PreReg.md`
for the pre-registered real-data result this artifact operationalizes.
