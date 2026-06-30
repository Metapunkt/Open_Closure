# 00 — Learning Path

## Who This Is For

This module assumes the learner has already met:

- tensors, arrays and vector representations;
- supervised classification;
- train/validation/test splits;
- overfitting and distribution shift;
- embeddings and text encoders;
- attention at a practical level;
- basic PyTorch or Keras-style model training.

The goal is not to reteach these topics. The goal is to use Open Closure as a capstone that turns
them toward trustworthy system design.

## The Prior Learning Trajectory

The previous path teaches a learner to ask:

- Can the model learn the pattern?
- Does it generalise on held-out data?
- Does a larger or better architecture help?
- Can we inspect what it attends to?

Open Closure adds new questions:

- Was the model allowed to use every input it saw?
- If not, can we make forbidden inputs computationally unreachable?
- Can we prove the decision did not depend on those forbidden inputs?
- What happens when a forbidden shortcut helps in-distribution and fails out-of-distribution?

This is a move from prediction alone to **auditable, constraint-respecting prediction**.

## The Conceptual Upgrade

In ordinary supervised learning, the training example is usually treated as a bundle of evidence the
model may use freely. If a feature helps reduce loss, the model is rewarded for using it. This is
fine when every feature is legitimate. It becomes unsafe when the input bundle contains material that
is predictive but off-limits.

Open Closure adds a governance layer to the familiar learning problem. The model still trains with a
loss, still consumes vectors, and still learns attention weights. The difference is that some rows in
the input are marked as forbidden before the attention softmax. Those rows are not merely discouraged.
They are removed from the path by which the decision is computed.

This matters because many ML failures are not failures to fit the training data. They are failures to
respect the difference between:

- what is statistically useful;
- what is epistemically or ethically admissible;
- what remains robust when the deployment setting changes.

The workbook uses Open Closure to make that difference concrete.

## Course Shape

Each lesson uses the same pattern:

1. **Prior concept refreshed** — what the learner already knows.
2. **Open Closure extension** — what changes here.
3. **Hands-on lab** — a concrete command or code exercise.
4. **Reflection question** — the trust/system-design lesson.

## Expected Outcome

By the end, the learner should be able to:

- build a `ClosureExample` by hand;
- explain the difference between a forbidden mask and a learned rationale;
- read where the hard mask is applied in `ClosureRouter`;
- compare `ClosureRouter` with `FullAttentionBaseline`;
- run `audit()` and explain what leakage means;
- build a closure from schema or provenance;
- know when Open Closure applies and when it does not.

## Checkpoint: What Should Already Feel Familiar?

Before starting, the following should not feel mysterious:

- an input matrix with shape `(n_items, dim)`;
- a binary classifier trained with cross-entropy;
- train vs test vs out-of-distribution splits;
- vector similarity and attention scores;
- changing a test distribution to expose shortcut learning;
- reading a small PyTorch module and following its `forward()` method.

If any of these feel weak, the Open Closure material can still be followed, but the learner should
pause at the bridge notes and connect each new term back to the older concept.

## Recommended Session Plan

| Session | Focus | Time |
| --- | --- | ---: |
| 1 | Problem framing and shortcut failure | 60–90 min |
| 2 | `ClosureExample` and first router lab | 90 min |
| 3 | Masked attention reading guide | 60–90 min |
| 4 | Closure construction from schema/provenance | 90 min |
| 5 | Use case labs and audit traces | 90–120 min |
| 6 | Latent SEEDS synthesis | 60 min |

## First Command

Start with the most direct contrast:

```bash
python closure_router/demos.py shortcut
```

The point is not just to read the result. Ask:

- What did the bolt-on model use?
- Why did it look good in-distribution?
- Why did it fail out-of-distribution?
- Why does leakage matter even when accuracy looks acceptable?

## Answer Key: First Command

Good answers should include:

- The full-attention or bolt-on model can look strong in-distribution because it can exploit the
  forbidden shortcut.
- The same model can fail out-of-distribution because the shortcut no longer points the same way.
- Leakage measures whether a decision changes when the truly forbidden inputs are removed.
- A model can be accurate for the wrong reason. Open Closure is about controlling the reason, not
  only improving the score.

