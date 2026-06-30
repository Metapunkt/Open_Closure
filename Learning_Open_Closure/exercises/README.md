# Exercises

Run these from the project root:

```bash
python Learning_Open_Closure/exercises/01_tiny_closure.py
python Learning_Open_Closure/exercises/02_mask_invariance.py
python Learning_Open_Closure/exercises/03_provenance_policy.py
```

Each exercise is intentionally small. The point is not to produce a benchmark result, but to make a
single concept visible:

- `01_tiny_closure.py` — why a forbidden shortcut can help in-distribution and fail OOD.
- `02_mask_invariance.py` — why changing a forbidden node does not move the routed model.
- `03_provenance_policy.py` — how raw text becomes a closure through source rules.

## Expected Patterns

The exact numbers can vary if you edit seeds or training sizes, but the expected patterns are:

| Exercise | Expected signal |
| --- | --- |
| `01_tiny_closure.py` | `ClosureRouter` keeps leakage at `0.00` and holds up OOD; the full-attention baseline can collapse when the forbidden shortcut reverses. |
| `02_mask_invariance.py` | Changing only a forbidden node gives `ClosureRouter` probability shift `0.00000000` or extremely close to it. |
| `03_provenance_policy.py` | Changing the blocked source list changes which items are `BLOCKED`; it does not change their relevance/salience. |

## If A Result Looks Wrong

- Check that you ran from the project root.
- Check that `closure_router` imports from this repository, not another installed package.
- If `ClosureRouter` moves after changing only a forbidden node, inspect the `forbidden_mask`.
- If the provenance lab feels surprising, separate the two questions: "is this item relevant?" and
  "is this item admissible?"

