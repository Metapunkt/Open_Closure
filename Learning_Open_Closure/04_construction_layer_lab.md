# 04 — Closure Construction Lab

## Prior Concept Refreshed

In practical deep learning, preprocessing often turns raw records or text into tensors. The usual
question is:

> How do we represent the input so the model can learn?

Open Closure adds a second preprocessing question:

> Which inputs may the model use at all?

That is the job of the closure-construction layer.

In earlier ML workflows, preprocessing is often judged by whether it helps the model learn: scaling,
tokenisation, embedding quality, missing-value handling and so on. In Open Closure, preprocessing has
an additional responsibility. It must preserve a trustworthy distinction between allowed and
forbidden inputs. A perfectly vectorised forbidden field is still forbidden.

## Three Construction Regimes

### 1. Structured records

Use `SchemaClosureBuilder` when your data has known fields:

```python
schema = Schema.of(
    allowed_numeric=("income", "debt_ratio"),
    forbidden_categorical=("zip_group", "gender"),
)
builder = SchemaClosureBuilder(schema, dim=24).fit(train_records)
examples = builder.build_many(train_records, labels)
```

This is reliable because the schema supplies the admissibility boundary.

Structured records are the easiest case because the policy can be declared before any individual
example is seen. For example:

```text
income             allowed
debt_ratio         allowed
late_payments      allowed
zip_group          forbidden
gender             forbidden
```

The model is not asked to infer why `gender` is forbidden. The schema says it is forbidden, and the
router enforces that boundary.

### 2. Raw text with provenance

Use `ClosureConstructor` + `ProvenanceRule` when each text item has a known source:

```python
constructor = ClosureConstructor(
    encoder=encoder,
    admissibility_rules=[ProvenanceRule(["promo", "autogen"])],
)
```

This is reliable when provenance is reliable. The model does not infer forbidden-ness from meaning;
it follows the source rule.

Provenance is useful because it can be known without interpreting the sentence. A sentence may be
well-written, relevant and persuasive, but if it comes from a promotional source, the policy may still
exclude it.

### 3. Content-based detection

Use `TextClosureBuilder` only as a prototype. Gate 86 showed that content-only admissibility
detection can be informative but still too leaky for a hard guarantee.

This is the hard case because the system is trying to infer a rule from the same semantic material
the model wants to use. Gate 86 found that a detector can be better than chance and still not good
enough. Faithfulness is a hard per-item requirement. Every missed forbidden item becomes a possible
leak.

## Lab 1: Construction Demo

Run:

```bash
python closure_router/closure.py
```

Look for:

- structured record example;
- text example;
- `uncertain -> excluded (fail-safe)`;
- `provably_faithful: True`.

## Lab 2: Provenance Policy

Run:

```bash
python Learning_Open_Closure/exercises/03_provenance_policy.py
```

Then change the blocked sources:

```python
ProvenanceRule(["promo"])
ProvenanceRule(["promo", "autogen"])
ProvenanceRule(["rumour"])
```

Watch how the constructed closure changes.

Interpret the output in two columns:

```text
salience / role   = relevance axis
BLOCKED or not    = admissibility axis
```

The lab is designed so an auto-generated item can be highly salient. If your policy blocks `autogen`,
that item is still blocked. This is the main construction lesson.

## Lab 3: Compare Source And Content

Take this sentence:

```text
This product is a clinically proven breakthrough.
```

Ask two different questions:

1. Is it relevant?
2. Is it admissible?

It may be relevant to the claim and still inadmissible because it came from `promo`. This is the
core construction lesson.

### Worked Answer

For the sentence:

```text
This product is a clinically proven breakthrough.
```

- **Relevant?** Probably yes, if the query asks whether the product works.
- **Admissible?** Not if it comes from the product's promotional website and the policy excludes
  promotional evidence.

The same sentence could become admissible if it came from a peer-reviewed study. This shows why
admissibility is not only a property of content. It can be a property of source, context and policy.

## Reflection

Good preprocessing is not just vectorisation. In Open Closure, preprocessing includes a policy
boundary. The quality of that boundary determines whether the audit guarantee means anything.

## Checkpoint Answers

1. **Why are structured records easiest?** Field roles can be declared by schema before training or
   inference.
2. **Why is provenance safer than content inference?** Provenance can be known from metadata; content
   inference is probabilistic and can miss forbidden items.
3. **What does `uncertain -> exclude` protect?** It protects the guarantee by refusing to silently
   admit doubtful items.
4. **What does it cost?** It can remove useful evidence and lower accuracy. That is the measured
   tradeoff.

