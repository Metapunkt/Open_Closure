# 88b — Consolidated summary (plain-language)

**Status:** Companion to `88_ANN_Consolidated_Summary.md`, updated after the Note 89 naming pivot to
**Open Closure**. Same content, written to be easy to understand: what we built, what makes it unique,
what it is useful for, how to use it, the components, and whether they are used separately or
together. No new claims.

---

## The one idea behind everything

Most models look at all their inputs and decide. Ours is built around a different discipline:
**some inputs are off-limits, and the decision must *provably* not use them.**

The central object is a **closure** — a bundle of input items where each item is tagged on two
separate axes:

- **Relevance** (how on-topic is it?): `selected` / `complement` / `latent` — *descriptive*, advisory only.
- **Admissibility** (is it *allowed* to influence the decision?): `blocked` or not — *normative*, and
  the only thing that is actually enforced.

The key insight is keeping those apart. A promotional blurb might be the *most relevant* sentence in
the pile and still be **forbidden** because of where it came from. Relevance is about content;
admissibility is about rules. We never let one masquerade as the other.

## The components (and what each does)

Think of it as a small assembly line with three stations.

**1. The Closure Construction Layer** — *turns raw stuff into a tagged closure.*
You feed it records or text; it segments them, scores relevance, and applies your admissibility rules
to mark the forbidden set. It has a strict fail-safe: **if it is unsure whether something is
forbidden, it excludes it** ("when uncertain, exclude"). Three flavors:

- `SchemaClosureBuilder` — for structured records (you declare which fields are forbidden).
- `ClosureConstructor` + `ProvenanceRule` — for raw text where "forbidden" is decided by
  **source/origin** (e.g. "auto-generated text is not citable").
- `TextClosureBuilder` — a prototype for inferring forbidden-ness from content (the hard case; see below).

**2. The Closure Router** — *the decision-maker, and the star of the show.*
It is attention-based: it reads the closure, makes a decision (a classification), and **physically
removes the `blocked` items from its attention** so they cannot affect the outcome. It then gives you
two things an ordinary model does not:

- `audit()` — a **proof**: it removes the forbidden inputs and shows the decision did not change at
  all (leakage = 0).
- `explain()` — a human-readable trace of exactly what was *used* vs *provably ignored*.

**3. BSE (Bounded Symbolic Expander)** — *bounded generation with a receipt.*
A generator that produces output along with a sufficient, auditable trace of what it drew on. It is
the "create, but stay within bounds and show your work" sibling.

Collectively this family is **Open Closure**, unified by the shared closure grammar. The older
**ANN / Artrhythmetic Neural** name is now treated as historical framing, not the public name.

## What makes it unique (honestly)

Being straight, because the project's credibility rests on it:

- **It is *not* a novel neural mechanism.** Under the hood it is role-guided masked attention, which
  is prior art. We tested the culturally-grounded "novel operator" idea and it added nothing
  measurable, so we do not claim it.
- **What *is* distinctive is the guarantee + the framing.** Almost everything in ML is probabilistic
  and best-effort. This gives a **hard, audited guarantee**: "this decision provably did not use X."
  Two payoffs:
  - **Faithfulness** — leakage is exactly 0, and you can prove it.
  - **Robustness** — a misleading shortcut hidden in the forbidden channel *cannot* fool the decision,
    even when the data shifts. (A normal model that peeks at it gets fooled; we showed this on real data.)

So the uniqueness is not "smarter," it is **"trustworthy and provable, by construction."**

## What it is useful for

Anywhere you have **both** (a) a boundary a trusted source can mark ("must not use X"), and (b) a need
to *prove* the boundary was respected:

- **Compliance / fairness** — prove protected attributes (zip, age, gender) never touched a lending decision.
- **Privacy / leakage prevention** — prove restricted fields did not influence an output.
- **"Decide only on admissible evidence" assistants** — gate which retrieved sources may inform an
  answer based on their provenance (validated against Synesyn's store, Note 87).
- **Creative constraint discipline** — keep work that survives when banned clichés are structurally removed.

It is **not** a better classifier — it usually trades a little raw accuracy for the guarantee. The win
is trust, not the score.

**One honest limit:** the forbidden mask must come from a *reliable* signal — a schema or
**provenance** (where something came from). We tested whether you could instead *infer* "forbidden"
from the *meaning* of text, and found you cannot trust it: faithfulness is a hard per-item rule, so
even a decent detector leaks (Note 86). So use it where admissibility is grounded in something solid.

## Separately or in concert?

**Both — by design.**

- **In concert** they form an end-to-end pipeline: *raw input → Construction Layer (build the tagged
  closure) → Closure Router (decide + prove) → audited decision.* BSE plugs in when you need bounded
  *generation* instead of a decision.
- **Separately** is completely valid too. The Closure Router is the standout and is usable on its own:
  if you already have feature vectors and a forbidden mask, you skip construction entirely and just
  call it. BSE stands alone as a generator. The Construction Layer is only needed when your inputs are raw.

The glue is the **closure interface** — anything that produces or consumes that tagged-item structure
is a member of the family.

## How it relates to Latent SEEDS

**Latent SEEDS** is the larger research trajectory. It asks how latent possibility can be seeded,
expanded into structured fields, selected or collapsed into outcomes, and traced. **Open Closure** is
one validated technical outcome inside that trajectory. It does not solve all of Latent SEEDS, but it
does solve one bounded problem: once a field of possible inputs exists, it can make the closure
explicit, enforce what is admissible, and prove what was not used.

So the relationship is:

- **BSE** is closer to the seed-to-field side of Latent SEEDS.
- **Closure Construction** turns raw materials into role-tagged closures.
- **Closure Router** handles the field-to-decision side, enforcing blocked items and producing an
  audit trail.

In short: Open Closure is the closure-enforcement and audit layer emerging from the Latent SEEDS
trajectory. The fuller crosswalk is in `90_Open_Closure_in_Latent_SEEDS.md`.

## How to use it

Runnable demos and worked applications (each finishes in well under a minute):

```bash
# The same guarantee told four ways:
python closure_router/demos.py {shortcut,fairness,leakage,evidence,all}

# Complete worked applications:
python closure_router/usecase_lending.py               # fair lending: prove protected fields unused
python closure_router/usecase_artist_grant.py          # counter-prestige shortlisting
python closure_router/usecase_material_filter.py        # constraint-pure creative selection
python closure_router/usecase_evidence_provenance.py    # raw text -> construct -> decide
python closure_router/usecase_synesyn_context_gating.py # Synesyn-shaped validation + audit artifacts

# Construction layer on its own:
python closure_router/closure.py
```

Minimal API (the core loop):

```python
from closure_router import ClosureExample, ClosureRouter

ex = ClosureExample(
    node_vectors=...,                     # (n_items, dim) features
    forbidden_mask=[False, False, True],  # last item must NOT influence the decision
    label=1,
    query_vector=...,                     # optional: what you're deciding about
)

model = ClosureRouter(input_dim=dim, n_classes=2).fit([ex, ...])
model.predict(ex)
model.audit([ex, ...])    # -> leakage_rate: 0.0, provably_faithful: True
model.explain(ex)         # -> used_inputs / provably_ignored_inputs
```

## Where to read more

- Fullest written version with the evidence behind each claim: `88_ANN_Consolidated_Summary.md`.
- Developer-facing entry point: `closure_router/README.md`.
- Former system framing: `85_ANN_System_Positioning.md`; current naming pivot:
  `89_Open_Closure_Pivot.md`; Latent SEEDS crosswalk:
  `90_Open_Closure_in_Latent_SEEDS.md`; frontier test: `86_...PreReg.md`; Synesyn validation:
  `87_Synesyn_Closure_Router_Validation.md`.
