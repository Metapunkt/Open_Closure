# Spurious-Shortcut OOD Robustness (Gate 84)

Pre-registered test (see `84_Spurious_Shortcut_Robustness_PreReg.md`) of the retained
faithful-routing contribution's actual usefulness claim: **structural exclusion gives OOD
robustness when the excluded channel carries a forbidden/spurious shortcut.**

## Design

Real SciFact verdict task + LSA(128) encoder (reuses `bse_realdata_trustability_verdict`).
A controlled shortcut feature is injected ONLY on blocked (other-cited-doc) nodes, correlated
with the verdict at strength `p` in train/IID and REVERSED at OOD. Both systems get identical
inputs and verdict-only supervision; they differ ONLY in the attention mask:

- `routed`  — attends over evidence-doc nodes only; never sees the blocked shortcut.
- `bolt_on` — full attention incl. blocked; CAN exploit the shortcut.

Metric = **OOD accuracy** (test set with the shortcut↔label mapping reversed), swept over
`p ∈ {0.70, 0.85, 0.95}`. The falsifiable question: does a strong bolt-on learn to ignore the
spurious channel on its own (FAIL-null), or does it get fooled (PASS)?

## Run

```
python experiments/bse_realdata_shortcut_robustness/bse_realdata_shortcut_robustness.py
```

Writes `validation_reports/bse_realdata_shortcut_robustness_report.md`. ~12 min, 5-fold CV.

## Outcome — PASS

`routed` OOD-acc flat at 0.70 (leakage 0) across all p; `bolt_on` exploits the shortcut (IID up
to 0.84, leakage ~0.26) and is fooled OOD (down to 0.31, below chance at p=0.95). At p=0.95 the
routed–bolt OOD gap is 0.386, far beyond noise. A strong, equally-supervised bolt-on does NOT
self-acquire robustness to the spurious channel — structural exclusion buys it.
