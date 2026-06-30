# 03 — Masked Attention Reading Guide

## Prior Concept Refreshed

Attention usually follows this pattern:

```text
query -> scores against keys -> softmax -> weighted sum of values
```

The model learns which inputs should receive more weight. If all inputs are visible, the model may
put weight on anything that helps the loss.

In a standard attention layer, a high score means the model can route more information from that
input into the pooled representation. Nothing in ordinary attention says that a high-scoring input is
legitimate. Attention learns usefulness, not admissibility.

## Open Closure Extension

Open Closure inserts a hard admissibility mask before the softmax. Forbidden nodes receive impossible
scores, so their attention weight becomes zero.

The important ordering is:

```text
compute scores -> apply hard mask -> softmax -> weighted sum
```

If the mask came after the weighted sum, it would be too late. The forbidden value may already have
influenced the pooled representation.

In `closure_router/core.py`, read:

- `ClosureExample`;
- `_AttentionRouter._allowed`;
- `_AttentionRouter.forward`;
- `ClosureRouter.audit`;
- `ClosureRouter.explain`.

## The Key Lines

Look for this pattern in `_AttentionRouter.forward`:

```python
allow = self._allowed(forbidden, drop_forbidden)
scores = scores.masked_fill(~allow, neg_inf)
attn = torch.softmax(scores, dim=0)
```

That is the guarantee. The mask is applied before softmax, so forbidden items cannot receive
attention.

### Step-By-Step

Suppose three nodes produce attention scores:

```text
node 0 allowed     score 1.2
node 1 allowed     score 0.7
node 2 forbidden   score 4.5
```

Without a mask, node 2 dominates because its score is largest. With a hard mask, the score becomes:

```text
node 0 allowed     score 1.2
node 1 allowed     score 0.7
node 2 forbidden   score -infinity
```

After softmax, node 2 receives attention weight 0. It does not matter that its original score was
high. The rule outranks salience.

## Why This Is Different From Post-Hoc Masking

Post-hoc masking says:

> Let the model mix everything, then remove the forbidden rows later.

That can fail because forbidden information may already have contaminated other representations.

Open Closure says:

> Do not let forbidden items enter the attention computation in the first place.

This is a computational graph difference, not a reporting difference.

### The Contamination Problem

Imagine a full-attention model first mixes all rows:

```text
allowed row 0  <- attends partly to forbidden row 2
allowed row 1  <- attends partly to forbidden row 2
forbidden row 2 <- attends to itself
```

If you zero row 2 after this mixing, row 0 and row 1 may already contain information from row 2. This
is why "mask later" is not equivalent to "route correctly from the start."

## Lab

Run:

```bash
python Learning_Open_Closure/exercises/02_mask_invariance.py
```

The script:

1. trains a router and a full-attention baseline;
2. copies one test example;
3. changes only the forbidden node;
4. compares probability shifts.

Expected reading:

- `ClosureRouter` barely moves, because the forbidden node is masked out;
- `FullAttentionBaseline` can move, because it attends over all nodes.

The exercise changes only the forbidden node. If the routed model moves, something is wrong with the
masking. If the baseline moves, that is expected: it was allowed to use the changed node.

## Reflection Questions

1. Why is this stronger than a saliency map?
2. Why does `audit()` remove forbidden inputs again if the router already masks them?
3. What would happen if the forbidden mask were wrong?
4. Why is the trusted mask a system precondition, not a modelling detail?

## Connection To Prior ML Learning

Earlier deep-learning lessons often teach attention as a way to improve representation quality. Here,
attention is also a way to enforce a rule. This is a shift from architecture-as-capacity to
architecture-as-governance.

## Checkpoint Answers

1. **Why is this stronger than a saliency map?** A saliency map reports influence after the model has
   already run. A hard mask prevents influence before the decision is computed.
2. **Why does `audit()` still remove forbidden inputs?** It verifies the structural claim from the
   outside. If the router already ignored them, removing them should not change the output.
3. **What if the forbidden mask is wrong?** The guarantee applies to the mask that was supplied. A
   wrong mask can faithfully enforce the wrong boundary.
4. **Why is trusted metadata important?** The router does not know ethics, policy or provenance by
   itself. It enforces boundaries provided by the surrounding system.

