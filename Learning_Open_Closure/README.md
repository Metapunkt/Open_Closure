# Learning Open Closure

This folder is a bridge workbook for learners who have already covered a practical deep-learning path
such as *Deep Learning with Python* and a hands-on neural networks course. It does not start from
tensors, backpropagation or classification. It assumes those ideas are familiar, then uses **Open
Closure** to consolidate and extend them toward auditable, constraint-respecting ML systems.

The central shift is:

> You already know how to train models that predict. This module asks what must be true for a model
> to make a decision while proving that some inputs had no effect.

## Learning Goals

By the end, a learner should understand:

- how `ClosureExample` extends familiar tensors and feature matrices;
- how query-conditioned attention pooling becomes a governance mechanism when hard masks are applied;
- why post-hoc explanations are weaker than enforced exclusion;
- how spurious shortcuts create in-distribution success and out-of-distribution failure;
- how schema and provenance can supply reliable admissibility boundaries;
- why content-inferred admissibility remains the hard frontier;
- how Open Closure fits within the larger Latent SEEDS trajectory.

## What This Adds To Previous Learning

The earlier learning trajectory teaches a learner how to make models learn useful representations.
Open Closure uses those same foundations, but asks a different kind of question:

| Previously learned | Revisited here as |
| --- | --- |
| Tensor rows / feature vectors | `node_vectors`, one row per candidate input item |
| Binary or multiclass classification | A decision over a set of evidence items |
| Attention pooling | A route through allowed inputs only |
| Regularisation and generalisation | Robustness under shortcut reversal |
| Interpretability | Enforced non-use plus an audit trace |
| Data preprocessing | Closure construction and admissibility policy |
| Metadata | A source of trustworthy boundaries, especially provenance |

So the module is not only about one package. It is a way to re-understand attention,
representations, evaluation and trust after learning how standard models are trained.

## Suggested Order

Printer-friendly single-file version:

```text
Open_Closure_Learning_Manual_Print.html
```

Open it in a browser and print to paper or PDF. It includes the full learning path, labs, reflection
questions, and exercise index in one document.

The HTML file is generated from the Markdown lessons using:

```bash
python Learning_Open_Closure/build_print_manual.py
```

If you edit the `.md` files, rerun that command so the printable manual stays in parity with the
source lessons.

1. `00_learning_path.md` — the course map and prerequisites.
2. `01_from_deep_learning_to_open_closure.md` — why this follows naturally from prior ML learning.
3. `02_closure_interface_lab.md` — the main data structure and first hand-built closure.
4. `03_masked_attention_reading_guide.md` — guided reading of `closure_router/core.py`.
5. `04_construction_layer_lab.md` — schema, provenance and raw-input construction.
6. `05_usecase_labs.md` — applied labs across the shipped examples.
7. `06_open_closure_and_latent_seeds.md` — conceptual placement inside Latent SEEDS.
8. `exercises/` — small runnable scripts for hands-on checks.

Run examples from the project root:

```bash
python Learning_Open_Closure/exercises/01_tiny_closure.py
python Learning_Open_Closure/exercises/02_mask_invariance.py
python Learning_Open_Closure/exercises/03_provenance_policy.py
```

## Relation To The Codebase

The learning material uses the existing package rather than a separate teaching implementation:

- core API: `closure_router/core.py`;
- construction layer: `closure_router/closure.py`;
- worked applications: `closure_router/usecase_*.py`;
- conceptual summary: `88b_Consolidated_Summary.md`;
- Latent SEEDS crosswalk: `90_Open_Closure_in_Latent_SEEDS.md`.

