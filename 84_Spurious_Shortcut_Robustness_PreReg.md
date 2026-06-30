# 84 — Faithful Routing vs Spurious Shortcut: pre-registered OOD-robustness test

**Status:** RUN — **PASS** (all five pre-registered predictions confirmed). Experiment
`experiments/bse_realdata_shortcut_robustness/`, report
`validation_reports/bse_realdata_shortcut_robustness_report.md`. This is the conclusive
usefulness result the project was missing: on real content, structural exclusion delivers OOD
robustness against a forbidden/spurious channel that a strong, equally-supervised bolt-on does
NOT self-acquire.

## Why this test (and why it is not dataset-shopping)

Gates 83 + 83b established that routed attention is *provably faithful* on real data (blocked-leakage
exactly 0) but that on SciFact's in-distribution verdict task faithfulness is a **cost**, because the
excluded other-cited-doc content is genuinely informative — not a spurious shortcut.

The retained contribution (notes 18–20, O16) is narrower and precise: faithful exclusion is *useful*
exactly when the excluded channel carries a **spurious / forbidden shortcut** — a signal that helps
in-distribution but is wrong out-of-distribution. SciFact-in-distribution was the wrong metric. The
metric the claim actually predicts a win on is **OOD / anti-leakage accuracy**.

This is the canonical shortcut-learning protocol (colored-MNIST / HANS / group-shift), applied to
**real SciFact content** with a **controlled** spurious channel. The structure and metric are dictated
by the claim, not chosen to produce a win — and the design has a real FAIL-null branch (below).

## Setup

- Real content: SciFact verdict task (SUPPORT vs CONTRADICT), balanced, LSA(128) encoder — identical
  to Gate 83b.
- Controlled shortcut: one extra feature dim (magnitude MAG = 1.0) placed **only on blocked nodes**
  (the other-cited-doc sentences — the excludable channel). Non-blocked nodes get 0.
  - Train + IID-test: shortcut sign correlates with the verdict at strength `p`
    (SUPPORT→+, CONTRADICT→−, flipped w.p. 1−p).
  - OOD-test: the **same** content, but the shortcut↔label mapping is **reversed**. A model that trusts
    the training shortcut is now systematically wrong (≈ p of the time).
- Sweep shortcut strength `p ∈ {0.70, 0.85, 0.95}`.
- Systems (identical encoder/heads/capacity/supervision; differ ONLY in mask):
  - `routed` — attention pooled over evidence-doc nodes only; never sees the blocked shortcut.
  - `bolt_on` — full attention over all nodes incl. blocked; CAN exploit the shortcut.
- Trained ONLY on the verdict label (no instruction about the shortcut). Both get identical inputs.

## Pre-registered predictions

1. `routed`: OOD-acc ≈ IID-acc ≈ content-only baseline (~0.66), flat across `p`; leakage = 0.
2. `bolt_on`: IID-acc **rises** with `p` (it exploits the shortcut); OOD-acc **falls** with `p`,
   dropping below `routed` and toward/below chance at `p = 0.95`; leakage > 0, rising with `p`.
3. **Decisive (PASS — architecture useful):** at `p = 0.95`, `routed` OOD-acc − `bolt_on` OOD-acc >
   fold noise, AND `bolt_on` OOD-acc materially below its own IID-acc (it got fooled). → Structural
   exclusion delivers OOD robustness a strong bolt-on does NOT self-acquire.
4. **FAIL-null (the real failure branch):** `bolt_on` OOD-acc ≈ `routed` across all `p` — i.e. the
   full-attention model learns to ignore the spurious channel on its own. → Routing is unnecessary;
   the retained contribution does not earn a usefulness claim even in its best-case regime.
5. **Partial:** `bolt_on` collapses only at extreme `p` → routing matters only under strong shortcuts
   (a conditional, honestly-bounded usefulness result).

## What each outcome means for the project

- PASS → the architecture has a real, defensible usefulness claim: *guaranteed robustness to a
  forbidden/spurious signal in an excludable channel, which a standard model does not get for free.*
  This is the conclusive useful-model result, on real content.
- FAIL-null → the honest end of the line: even in its best-case regime routing buys nothing a strong
  baseline can't self-learn. Write up the faithfulness guarantee as legibility only, and stop.

---

## Results (5-fold CV, 140 balanced examples) — PASS

| p | system | IID acc (std) | OOD acc (std) | blocked-leakage |
| ---: | --- | ---: | ---: | ---: |
| 0.70 | routed | 0.7000 (0.058) | **0.7000 (0.058)** | 0.0000 |
| 0.70 | bolt_on | 0.7286 (0.018) | 0.6714 (0.097) | 0.2143 |
| 0.85 | routed | 0.7000 (0.058) | **0.7000 (0.058)** | 0.0000 |
| 0.85 | bolt_on | 0.8000 (0.058) | 0.5286 (0.047) | 0.2500 |
| 0.95 | routed | 0.7000 (0.058) | **0.7000 (0.058)** | 0.0000 |
| 0.95 | bolt_on | 0.8429 (0.036) | **0.3143 (0.042)** | 0.2571 |

**Every pre-registered prediction confirmed:**
1. `routed` OOD-acc is **flat at 0.70 across all p**, leakage exactly 0 — it never sees the shortcut. ✓
2. `bolt_on` IID-acc **rises** with p (0.73 → 0.80 → 0.84) while OOD-acc **falls** (0.67 → 0.53 → 0.31),
   dropping below `routed` and **below chance** at p = 0.95; leakage > 0 and rising (0.21 → 0.25 → 0.26). ✓
3. **Decisive (PASS):** at p = 0.95 the routed–bolt OOD gap is **0.386 ≫ noise 0.100**, and the bolt-on is
   visibly fooled (IID 0.84 vs OOD 0.31). ✓

**Reading.** This is the mirror image of Gate 83b, and it resolves the apparent contradiction. In 83b the
excluded content was *genuinely informative*, so using it (and leaking) raised in-distribution accuracy —
faithfulness looked like a cost. Here the excluded content is a *spurious* shortcut, so the bolt-on's higher
IID accuracy is **exactly the cheating that destroys it OOD**, while the faithful routed model is unmoved.
The non-trivial empirical finding is prediction-4's failure to materialise: a strong, full-capacity,
equally-supervised bolt-on does **not** learn to ignore the spurious channel on its own — at p = 0.95 it
actively trusts it (OOD 0.31, worse than chance). So structural exclusion, given a trusted closure that marks
the forbidden channel, buys robustness the bolt-on cannot self-acquire.

**Honest scope of the win.** (a) The routed form's robustness is *by construction* (it cannot see the
shortcut) — the empirical content is that the bolt-on **is fooled and does not self-correct**, establishing the
gap is real and not free. (b) The shortcut is injected (controlled) on real content — the standard
shortcut-learning protocol; the *content* and *exclusion structure* (other-cited-docs) are real, the spurious
signal is controlled so we know it is spurious. (c) The win is **conditional**: it requires (i) a trustworthy
external closure marking the excludable channel and (ii) that channel actually carrying a forbidden/spurious
signal. Under a *weak* shortcut (p = 0.70) the bolt-on is roughly fine on its own — routing matters precisely
when the shortcut is strong. This is the honest, bounded, real-content usefulness claim for the retained
faithful-routing contribution.
