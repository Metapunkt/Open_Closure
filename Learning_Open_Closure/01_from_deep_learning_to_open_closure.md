# 01 — From Deep Learning To Open Closure

## Prior Concept Refreshed

In a standard deep-learning workflow, a model receives inputs, learns representations, and optimises
a loss. The main questions are usually about prediction:

- Does the loss go down?
- Does validation accuracy improve?
- Does the model generalise?
- Are the representations useful?

Attention is often introduced as a way for a model to weight input parts according to a query or
context. The model can learn which tokens, patches or features matter for the task.

In code, this often becomes a pattern like:

```text
input vectors -> neural layers -> logits -> loss -> optimiser step
```

The training loop does not know whether a feature is legitimate. It only knows whether the feature
helps reduce loss. This is why ordinary training can reward a model for using a shortcut that a human
or institution would reject.

## What Changes In Open Closure

Open Closure asks a different question:

> Can the model make a useful decision while proving that specific inputs had no effect?

This changes the role of attention. Attention is no longer only a performance mechanism. It becomes a
routing mechanism governed by an external boundary.

The external boundary is the **forbidden mask**:

```text
False = this item may influence the decision
True  = this item must not influence the decision
```

The mask is not learned by the router. It comes from a reliable source such as:

- a schema: this field is protected or restricted;
- provenance: this source is auto-generated, promotional or otherwise inadmissible;
- human review: this item is not allowed evidence.

This distinction is the first major conceptual upgrade. In earlier ML material, metadata is often
treated as another feature or as bookkeeping. In Open Closure, metadata can define the boundary of
what the model is allowed to use. Provenance is not just descriptive; it can become an admissibility
rule.

## Why A Normal Model Is Not Enough

A normal model may learn to use forbidden information if it helps. This can be invisible when train
and test data share the same shortcut. The problem appears when the shortcut changes.

Example:

- In training, a forbidden field correlates with the correct label.
- In deployment, that correlation reverses or disappears.
- A full-attention model that used the forbidden field fails.
- A hard-masked router never saw the field, so it is not fooled by it.

### Worked Intuition

Imagine a lending model. The applicant's repayment history is allowed. A neighbourhood code is
forbidden because it acts as a proxy for protected status. If the neighbourhood code correlates with
repayment in the training data, a normal model may use it. The validation score may improve. The
problem is that the model has learned a decision rule the system is not allowed to use.

Open Closure does not ask the model to be virtuous. It removes the neighbourhood code from the
attention route. If the model performs worse, that is an honest cost of respecting the boundary. If
the forbidden field was a spurious shortcut, the model may perform better under distribution shift
because it never learned the shortcut in the first place.

## Key Distinction

Open Closure is not a better classifier. It often accepts an accuracy tradeoff to gain a guarantee.

The guarantee is:

> If the forbidden mask is trusted, blocked inputs are physically excluded from attention, so they
> cannot affect the decision.

This is stronger than a post-hoc explanation. The model is not saying what it thinks it used after
the fact. Its computation made forbidden inputs unreachable.

### Evaluation Shift

Standard evaluation asks:

```text
accuracy = how often is the label correct?
```

Open Closure keeps accuracy, but adds:

```text
leakage = how often does the decision change when forbidden inputs are removed?
OOD robustness = what happens when a shortcut reverses or disappears?
```

This is the second conceptual upgrade. A model can have acceptable accuracy and still fail the
system requirement if leakage is nonzero.

## Lab

Run:

```bash
python closure_router/demos.py shortcut
```

Then answer:

1. Which model performs better in-distribution?
2. Which model performs better out-of-distribution?
3. What does `blocked-leakage` measure?
4. Why is the full-attention model's in-distribution success misleading?

## Reflection

Deep learning often teaches us to ask whether a model *can* use a signal. Open Closure asks whether a
model *may* use a signal. That is a system-design question, not just a modelling question.

## Checkpoint Answers

1. **Which model often performs better in-distribution?** The full-attention model may do better if
   the forbidden shortcut is predictive in the training distribution.
2. **Which model should hold up better when the shortcut reverses?** The Closure Router, because it
   never attends to the forbidden channel.
3. **What does leakage measure?** It measures whether the prediction changes when forbidden inputs are
   removed. For a faithful router with a trusted mask, leakage should be 0.
4. **Why is the full-attention model's success misleading?** It may be succeeding by using evidence
   that the decision process is not allowed to use.

