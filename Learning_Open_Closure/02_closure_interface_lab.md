# 02 — The Closure Interface Lab

## Prior Concept Refreshed

You already know examples as `(x, y)` pairs:

```text
x = features
y = label
```

For text or multimodal models, `x` is often a sequence or set of vectors. A classifier learns to map
those vectors to a label.

In many practical examples, `x` has a shape like:

```text
(batch_size, feature_dim)
```

or, for a sequence:

```text
(batch_size, sequence_length, feature_dim)
```

Open Closure is closer to the second case, but the "sequence" is not necessarily a sentence. It is a
set of candidate input items: fields, evidence snippets, retrieved chunks, source cards or creative
features.

## Open Closure Extension

Open Closure uses a richer example:

```python
ClosureExample(
    node_vectors=...,      # the input items as vectors
    forbidden_mask=...,    # which items must not influence the decision
    label=...,             # training/evaluation label
    query_vector=...,      # optional: what the decision is about
    node_labels=...,       # optional: human-readable audit names
)
```

The new idea is `forbidden_mask`. This turns a normal set of feature vectors into a closure: a field
of possible inputs with an admissibility boundary.

### Shapes To Track

For one decision instance:

```text
node_vectors    shape: (n_items, dim)
forbidden_mask  shape: (n_items,)
query_vector    shape: (dim,) or None
label           scalar class id
```

The mask must line up with the rows of `node_vectors`. If `node_vectors[2]` is a forbidden shortcut,
then `forbidden_mask[2]` must be `True`.

## The Two Axes

Do not confuse these:

| Axis | Meaning | Enforced? |
| --- | --- | --- |
| Relevance | Is the item on-topic? `selected / complement / latent` | No, trace only |
| Admissibility | Is the item allowed to affect the decision? `blocked` or not | Yes |

A highly relevant item may still be forbidden.

### Mini Example

```text
node 0: "trial showed improvement"       relevant, admissible
node 1: "trial had small sample size"     relevant, admissible
node 2: "product website says miracle"    highly relevant, forbidden
```

The product website may be very on-topic. It may even contain the clearest claim. Open Closure still
blocks it if the policy says promotional evidence is inadmissible. That is why relevance and
admissibility are separate axes.

## Lab 1: Smallest Working Example

Run:

```bash
python Learning_Open_Closure/exercises/01_tiny_closure.py
```

The script builds examples with:

- two admissible evidence nodes;
- one forbidden shortcut node;
- a label;
- a query vector.

It trains both:

- `ClosureRouter`, which cannot attend to the forbidden node;
- `FullAttentionBaseline`, which can attend to everything.

### Expected Output Pattern

You should usually see:

```text
ClosureRouter          high IID acc   high OOD acc   leakage 0.00
FullAttentionBaseline  very high IID  low OOD acc    nonzero leakage
```

The exact numbers may vary if you change seeds or training size. The pattern matters more than the
particular values.

## Lab 2: Inspect The Example

Open `Learning_Open_Closure/exercises/01_tiny_closure.py` and find:

- where `node_vectors` are created;
- where the forbidden mask is set;
- where `ClosureRouter` and `FullAttentionBaseline` are trained;
- where `audit()` is called.

Then change the number of training examples. Does the comparison still hold?

## Lab 3: Build Your Own Closure

Create a new `ClosureExample` with four nodes:

1. one strong allowed signal;
2. one weak allowed signal;
3. one neutral node;
4. one forbidden shortcut.

Questions:

- What happens if the forbidden shortcut is aligned with the label?
- What happens if it reverses at test time?
- Why does the router ignore the shortcut even if it is useful during training?

### Suggested Modification

Try changing:

```python
forbidden_mask=np.array([False, False, True])
```

to:

```python
forbidden_mask=np.array([False, False, False])
```

Now the router is allowed to use the shortcut. The point is to see that the guarantee is not magic.
It comes from the mask. If the mask says an item is allowed, the router may use it.

## Reflection

A `ClosureExample` is not just a data container. It is a contract:

> These are the possible inputs, and these are the inputs the decision is not allowed to use.

That contract is what lets the model later prove faithfulness.

## Checkpoint Answers

1. **What is the difference between `node_vectors` and `forbidden_mask`?** `node_vectors` holds the
   content representation. `forbidden_mask` holds the rule about which rows may be used.
2. **Can the router discover forbidden rows by itself?** No. The mask comes from outside the router.
3. **Why include `node_labels`?** They make audit traces readable for humans.
4. **What breaks if the mask has the wrong length?** The closure no longer lines up; the implementation
   raises an error because each node must have exactly one admissibility value.

