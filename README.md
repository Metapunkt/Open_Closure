# Open Closure

**Open Closure** is a small research prototype and learning package for constructing, enforcing, and auditing explicit closures.

Open Closure takes up Hilary Lawson's reference in the preface to his book 'Closure' to how his account of how humans enact closures; "has the potential to have practical application, not least perhaps in aiding our attempts to build an intelligent machine" as a direct invitation to engineers and AI researchers to use closure theory as a guide for designing systems that enact closure in the way human cognition does. 

The project began as a line of enquiry into the development of bespoke neural architecture formed around the concept of closure, amongst other research motivations. The earlier exploration of that trajectory did not however yield a novel neural architecture. The work that did survive scrutiny is narrower, but useful nonetheless and has emerged as what has now been named as Open Closure:

> Build decisions and generations over explicit, inspectable closures, enforce what must not be used, and audit the result.


## What It Contains

- `closure_router/`: the usable Python package.
- `Learning_Open_Closure/`: a workbook and print manual for learners coming from practical deep learning.
- `validation_reports/`: generated reports from the validation runs.
- `experiments/`: historical and diagnostic experiments.
- Numbered notes: the research audit trail that explains how the claim narrowed.

The current public-facing framing is defined in:

```text
89_Open_Closure_Pivot.md
90_Open_Closure_in_Latent_SEEDS.md
88b_Consolidated_Summary.md
REPOSITORY_SCOPE.md
```

## The Usable Model

The stable package is still called `closure_router` to avoid breaking imports and demos.

```python
from closure_router import ClosureExample, ClosureRouter

example = ClosureExample(
    node_vectors=...,               # one vector per candidate item
    forbidden_mask=[False, True],    # True means "must not influence the decision"
    label=1,
)

model = ClosureRouter(input_dim=example.node_vectors.shape[1])
model.fit([example])
report = model.audit([example])
```

The key guarantee is structural: when the closure marks an item as forbidden, `ClosureRouter` hard-masks it, so the decision cannot depend on that item. `audit()` verifies the non-use claim.

## When Open Closure Is Useful

Open Closure is useful when two conditions hold:

1. A trusted source can mark what is admissible and inadmissible.
2. You need a decision or generation trace that proves inadmissible material was not used.

Good fits include provenance-gated retrieval, privacy-restricted fields, fairness constraints, leakage prevention, and creative/research systems that need to preserve a visible account of what shaped a closure.

It is **not** a self-auditing model. If the system must infer forbidden content from text alone, the current result is negative: content detectors can be informative, but they do not provide the hard per-item guarantee needed for faithfulness. Schema, provenance, human review, or another trusted admissibility signal is still required.

## Run The Demos

From this folder:

```bash
python closure_router/demos.py all
python closure_router/usecase_artist_grant.py
python closure_router/usecase_material_filter.py
python closure_router/usecase_evidence_provenance.py
python closure_router/usecase_synesyn_context_gating.py
```

The use cases are dummy datasets, generated locally. They are meant to demonstrate the adapter shape: raw or structured inputs become closure items, the router makes a decision over allowed items, and the audit shows which items were used or ignored.

## Learning Material

The learning path is in:

```text
Learning_Open_Closure/
```

The printable manual is:

```text
Learning_Open_Closure/Open_Closure_Learning_Manual_Print.html
```

Regenerate it after editing the Markdown lessons:

```bash
python Learning_Open_Closure/build_print_manual.py
```

## Relation To Latent SEEDS

Open Closure is a technical outcome inside the larger **Latent SEEDS** research trajectory. Latent SEEDS asks how latent possibility can be seeded, expanded, navigated, collapsed, and traced. Open Closure addresses one validated part of that arc: once a field of possible inputs exists, make the closure explicit, enforce admissibility, and prove what a decision or generation did not use.

It is not the whole Latent SEEDS model. It is an instrument for trustworthy closure.

## Historical Notes

Files that mention **ANA**, **ANN**, or **Artrhythmetic Neural Attention** before `89_Open_Closure_Pivot.md` are historical. They should be read as the audit trail of the investigation, not as the current claim.

The current name and claim are:

```text
Open Closure: explicit, inspectable, enforceable closures over decisions and generations.
```
