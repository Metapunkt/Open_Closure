# 89 — Open Closure naming pivot

**Status:** Naming and positioning pivot. This note defines the point at which the project stops using
**ANN / Artrhythmetic Neural** as the public umbrella name and moves to **Open Closure**.

No empirical claim changes here. The code, demos, Gate 86 frontier result, and Gate 87 Synesyn
validation stand as already documented. This note only fixes the name and the communication policy.

**Repository update:** the project folder has now been renamed from
`Artrhythmetic_Neural_Attention` to `Open_Closure`. Historical file names and notes may still mention
ANA/ANN where they preserve the audit trail, but repository-facing documentation should lead with
Open Closure.

---

## Why pivot

`Artrhythmetic Neural` / `ANN` was an awkward attempt to preserve an acronym after the original ANA
mechanism claim had been narrowed. It made the current artifact sound less cogent than it is: the name
was serving the acronym, not the work.

The work that survived scrutiny is not best described as "Artrhythmetic Neural." It is best described
by the interface and guarantee it actually provides:

> **Open Closure**: a family of tools for constructing, enforcing, and auditing explicit closures.

The word **Open** matters because the closure is inspectable: the system shows what was used, what was
forbidden, and what was provably ignored. The word **Closure** matters because the shared object is a
role-tagged set of items (`selected / complement / latent / blocked`) with a hard admissibility
boundary.

## The pivot point

Historical notes up to and including `88_ANN_Consolidated_Summary.md` may mention **ANA** or **ANN**
because those were the names used while the research was unfolding. They should not be rewritten
wholesale; they preserve the audit trail of the project.

From this note forward, the current public umbrella is:

```text
Open Closure
```

Use **Open Closure** for the family / framework / public-facing deliverable. Use **Closure Router**
for the decision component. Use **BSE** for the bounded generation component. Use **closure
construction** for the raw-input-to-closure layer.

Avoid **ANN** as a project name going forward. It can appear only in historical references, e.g. "the
former ANN framing in Note 85."

## Current naming map

| Old / historical name | Current name / role |
| --- | --- |
| ANA | Historical research trajectory and original mechanism ambition |
| ANN / Artrhythmetic Neural | Superseded umbrella framing from Note 85 |
| Open Closure | Current umbrella/framework name |
| Closure Router | Decision component: role-masked attention over a trusted closure |
| BSE | Bounded generation component: produces output with a sufficient trace |
| Closure Construction Layer | Turns raw inputs into explicit closure structures |

## One-sentence description

**Open Closure is a framework for building decisions and generations over explicit, inspectable
closures: it separates what is relevant from what is admissible, enforces the forbidden boundary, and
produces an audit trail showing what was used and what was provably ignored.**

## What changes in code

The stable Python package and class names remain:

- package: `closure_router`
- primary class: `ClosureRouter`
- data interface: `ClosureExample`

This avoids breaking demos, imports, reports, and validation artifacts. A compatibility alias
`OpenClosureRouter` may exist for readability, but `ClosureRouter` remains the canonical API name.

## What does not change

- The novelty claim remains de-claimed: this is not a novel neural mechanism.
- The guarantee remains the same: forbidden inputs are hard-masked, so audited leakage is 0 when the
  forbidden mask is trusted.
- The precondition remains the same: a reliable source must supply the admissibility boundary
  (schema/provenance; content-only detection remains the open frontier measured in Gate 86).
- The Synesyn integration point remains the same: an opt-in Python admissibility gate between
  retrieval and context-pack build, writing `closure.v1` `symbolic_constraints` and the faithfulness
  proof.

