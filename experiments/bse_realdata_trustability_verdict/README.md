# Real-Data Trustability — SciFact VERDICT task (Gate 83b)

Fair, matched-accuracy follow-up to `experiments/bse_realdata_trustability_scifact/` (Gate 83),
fixing that run's two confounds.

## What it tests

Does faithful auditability (the decision respecting the closure's exclusions) require the
routed form on REAL data, **at no accuracy cost**, in a setup with no mask confound?

- **Task:** claim verdict (SUPPORT vs CONTRADICT) predicted from cited-document sentences — a
  real graph-level decision both architectures learn from *content* (not per-node role labels).
- **Mask = external citation metadata only:** which cited doc is the evidence doc vs the other
  cited docs. This does NOT reveal the verdict label, so the routed model is not handed the answer.
- **Encoder:** frozen TF-IDF(1,2) + Truncated-SVD (128-d LSA), credential-free, stronger than the
  64-d presence-hash used in Gate 83.

## Systems (identical encoder / 3 heads / capacity / verdict supervision; differ ONLY in mask)

- `routed`   — 3-head attention pooled over evidence-doc sentences only (blocked excluded).
- `bolt_on`  — 3-head full attention over all sentences incl. the other cited docs.
- `majority` — floor.

## THE metric

**blocked-leakage** = fraction of examples whose predicted verdict FLIPS when the
other-cited-doc (blocked) sentences are removed. Faithful → 0; leaky → > 0. Read at matched accuracy.

## Run

```
python experiments/bse_realdata_trustability_verdict/bse_realdata_trustability_verdict.py
```

Writes `validation_reports/bse_realdata_trustability_verdict_report.md`. ~5 min, 5-fold CV.

## Outcome (see report + `83_Real_Data_Trustability_Test_Scope.md` §83b)

FAIL-cost / TRADEOFF: `routed` is structurally faithful (leakage 0.0000) but pays ~13 acc points;
the `bolt_on` is more accurate AND leaks (0.1429) — it earns accuracy by using the excluded
sentences, so on SciFact "blocked" content is not inert and the trusted-closure premise does not
hold cleanly. Routing gives provable faithfulness, but not for free here.
