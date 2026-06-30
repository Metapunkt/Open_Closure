# 05 — Use Case Labs

## Purpose

These labs move from toy examples to domain-shaped workflows. The goal is to practise reading an Open
Closure system in terms of:

- task;
- allowed evidence;
- forbidden evidence;
- construction rule;
- audit result;
- residual risk.

Do not treat these as five unrelated demos. They are five versions of the same pattern:

```text
candidate inputs -> admissibility boundary -> routed decision -> audit trace
```

The domain changes. The guarantee does not.

## Lab A: Fair Lending

Run:

```bash
python closure_router/usecase_lending.py
```

Record:

- What is the decision?
- Which fields are allowed?
- Which fields are forbidden?
- What does the audit prove?
- Why would a normal model be risky here?

Prior ML connection: classification on tabular features.

Open Closure extension: protected fields are not just low-weighted; they are made unavailable.

Expected pattern:

- the decision is `APPROVE` or `DENY`;
- financial fields appear in the used side of the trace;
- protected or proxy fields appear in the ignored side;
- leakage should be 0.

## Lab B: Artist Grant Shortlisting

Run:

```bash
python closure_router/usecase_artist_grant.py
```

Record:

- What counts as artistic evidence?
- What counts as prestige/status shortcut?
- How does the audit trace support a counter-prestige review lane?

Prior ML connection: ranking or classification from structured features.

Open Closure extension: the system enforces a review policy rather than hoping the model learns it.

Expected pattern:

- proposal-quality fields should drive the shortlist decision;
- prestige/status fields should be listed as ignored;
- the useful output is not only a recommendation, but a panel-readable audit trace.

## Lab C: Material Filter

Run:

```bash
python closure_router/usecase_material_filter.py
```

Record:

- Which creative features are allowed?
- Which clichés are blocked?
- Why is this not a moderation tool?

Prior ML connection: classification for a domain-specific label.

Open Closure extension: creative constraints become auditable computational boundaries.

Expected pattern:

- material/sensory qualities should be used;
- banned clichés or references should be ignored;
- this tests whether a fragment still works under a chosen studio constraint.

## Lab D: Evidence Provenance

Run:

```bash
python closure_router/usecase_evidence_provenance.py
```

Record:

- What is the claim?
- Which sources are admissible?
- Which source is blocked?
- What happens to the bolt-on model out-of-distribution?

Prior ML connection: text classification and evidence aggregation.

Open Closure extension: source provenance determines admissibility, not sentence salience.

Expected pattern:

- journal/trial evidence is admissible;
- promotional text is blocked;
- the bolt-on model can look good in-distribution and fail when the promo cue flips.

## Lab E: Synesyn Context Gating

Run:

```bash
python closure_router/usecase_synesyn_context_gating.py
```

Record:

- What is the Synesyn-shaped decision point?
- Which source classes are forbidden?
- What store-schema artifacts are emitted?
- Why does this remain a validation harness rather than a Synesyn integration?

Prior ML connection: retrieval + context construction.

Open Closure extension: retrieved context is gated by provenance before it can influence a decision.

Expected pattern:

- retrieved chunks become candidate inputs;
- auto-generated or promotional chunks are blocked by provenance;
- emitted artifacts should include retrieval trace, context pack and closure record;
- the script self-validates store-shaped records when the sibling Synesyn repo is present.

## Comparison Table

Fill this after running the labs:

| Lab | Task | Allowed evidence | Forbidden evidence | Reliable boundary source | Audit result |
| --- | --- | --- | --- | --- | --- |
| Lending | | | | | |
| Artist grant | | | | | |
| Material filter | | | | | |
| Evidence provenance | | | | | |
| Synesyn gating | | | | | |

## Reflection

Across the use cases, the model architecture changes less than the system boundary does. That is the
lesson: trustworthy ML often depends on the surrounding structure as much as the classifier.

## Answer Key: Cross-Use-Case Pattern

After running all labs, a strong summary should say:

- The router's job is stable: make a decision while respecting the forbidden mask.
- The construction rule changes by domain: schema in lending, policy in grant review, studio rules in
  material filtering, provenance in evidence and Synesyn gating.
- The audit trace matters because it turns a claim of non-use into something inspectable.
- Accuracy alone is not enough. A high score can come from a forbidden shortcut.
- The method is useful when the forbidden boundary comes from a trusted source. It should not be sold
  as a model that discovers the boundary by itself.

## Extension Task

Design one new use case in the same format:

1. Name the decision.
2. List allowed evidence.
3. List forbidden evidence.
4. State the reliable source of the boundary.
5. Say what `audit()` should prove.

If step 4 is weak, the use case is not ready for Open Closure.

