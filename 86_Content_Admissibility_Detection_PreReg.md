# 86 — Content-based admissibility detection (pre-registered)

**Status:** RUN — **NEGATIVE** (informative-detector-but-insufficient). This is the single honest
experiment for the **one remaining open frontier** named in note 85: can `blocked` (admissibility) be
decided from **content/meaning alone**, reliably enough that the *constructed* closure is trustworthy?

---

## Result (RUN)

Verdict: **NEGATIVE**, but in the precise, useful sense — *not* "the detector is hopeless."

| | value |
| --- | --- |
| gold-mask verdict acc | **0.679** (floor 0.457) — signal clears the floor, so the test is valid |
| `none`-mask acc / leakage | 0.721 / 0.100 — blocked content *carries verdict signal* (over-excluding costs) |
| detector blocked AUC | **0.779** — genuinely informative, well above chance |
| best residual leakage over τ sweep | **0.104** (τ=0.50) — never reaches the ≤0.05 bar |

τ sweep (block iff `p_block ≥ τ`):

| τ | acc | residual leakage | frac excluded | blocked recall |
| ---: | ---: | ---: | ---: | ---: |
| 0.30 | 0.643 | 0.291 | 0.70 | 0.94 |
| 0.40 | 0.664 | 0.123 | 0.59 | 0.88 |
| 0.50 | 0.700 | 0.104 | 0.49 | 0.77 |
| 0.60 | 0.743 | 0.124 | 0.37 | 0.60 |
| 0.70 | 0.736 | 0.106 | 0.20 | 0.35 |

**The finding (why this is worth knowing).** A reasonably good content detector (AUC 0.78) is *still
not enough*, because **faithfulness is a hard per-item constraint** and therefore degrades to the
detector's **recall**: every missed block leaves truly-inadmissible content in the allowed set, so
~77–88% recall still yields ~10%+ provably-leaky decisions. Worse, pushing recall up by aggressive
exclusion (τ=0.30, 94% recall) makes the *thinned* decision brittle, so leakage *rises* to 0.29 and
accuracy drops. There is no operating point that is both faithful (≤0.05) and non-destructive. A
**soft, probabilistic content detector cannot supply a hard guarantee.** That is the precise reason
the trusted-closure precondition (a *reliable* admissibility signal — schema or provenance) stands for
content inputs, and it is the real boundary of the system.

Report: `validation_reports/bse_content_admissibility_detection_report.md`.

---

This is deliberately **one experiment, not a numbered march.** It tells us "what gives" before we
decide whether to push it into production (#3) or consolidate (#1).

---

## The question, made precise

The two validated members (Closure Router, BSE) assume a *trusted* closure. Structured records and
provenance-grounded text already run end to end, because there the admissibility signal is itself
reliable (a schema, a known source). The open case is when admissibility must be **inferred from the
text's content**.

We pose it on **real data** by reusing the SciFact verdict harness (Gate 83b), where a real,
provenance-grounded admissibility label already exists:

- `is_blocked = True`  -> sentence comes from a NON-evidence cited document.
- `is_blocked = False` -> sentence comes from the evidence document (admissible).

The detector is shown **only the sentence text and the claim** (NOT which document it came from) and
must predict admissibility. So the precise question is:

> **Can content stand in for provenance?** Is the provenance-derived admissibility label recoverable
> from content alone, well enough that a router fed the *predicted* mask stays faithful?

If yes, content-based construction is tractable and the remaining work is a labelling/verification
loop. If no, the trusted-closure precondition for content is real and stays.

---

## Design

Data: SciFact, balanced SUPPORT/CONTRADICT, 5-fold CV. Encoder: frozen TF-IDF(1,2)+Truncated-SVD
(LSA), credential-free — identical to Gate 83b. No LLM (none available; see Gate 82).

**Two stages per fold:**

1. **Verdict router (the consumer).** A 3-head query-conditioned attention model, trained on
   GOLD-masked train examples (decide the verdict from admissible sentences). Trained ONCE per fold;
   its weights do not depend on the test-time mask. This is the same routed model family as 83b.

2. **Admissibility detector (the thing under test).** A credential-free supervised classifier
   (logistic regression) trained on TRAIN sentence features to predict `is_blocked`. Features:
   the LSA sentence embedding and its difference from the claim embedding (content only — no
   provenance). `predict_proba` gives `p_block` per test sentence.

**At test time** we feed the verdict router three masks and measure each:

- `gold`   : the true `is_blocked`. Faithful reference (residual leakage = 0 by construction).
- `detect@tau` : block iff `p_block >= tau`. Sweep `tau` from aggressive (low; the FAIL-SAFE,
  uncertain->exclude regime) to permissive (high).
- `none`   : nothing blocked (allow all). Reference for how much verdict signal the blocked content
  carries (the 83b tradeoff).

**Metrics (per mask, mean over folds):**

- `verdict_acc` — task accuracy under that mask.
- `residual_leakage` — THE metric. Fraction of examples whose predicted verdict FLIPS when the
  **truly** (gold) blocked sentences are removed from the *already-detector-masked* allowed set. If
  the detector misses a truly-blocked sentence, the router attended to it -> removing it can flip the
  decision -> leakage > 0. This measures guarantee violation caused by detection error.
- `frac_excluded` — mean fraction of sentences the detector blocks (the cost/aggressiveness).
- `blocked_recall`, `blocked_precision`, `blocked_auc` — detector quality on the blocked class.

---

## Pre-registered verdicts (decided before looking)

Let `acc_gold` = verdict accuracy under the gold mask, `floor` = majority-class accuracy.

- **GUARD (signal check).** If `acc_gold <= floor + 0.05`, the verdict signal is too weak for leakage
  to mean anything -> `INCONCLUSIVE` (needs a stronger encoder), regardless of the detector.

Otherwise, over the `tau` sweep:

- **POSITIVE — content detection is tractable.** There exists a `tau` with
  `residual_leakage <= 0.05` AND `verdict_acc >= acc_gold - 0.05`. The constructed (predicted) closure
  is ~as good as the trusted one: content can stand in for provenance here.
- **PARTIAL — fail-safe works but is lossy.** `residual_leakage <= 0.05` is reachable only by
  over-excluding to the point that `verdict_acc < acc_gold - 0.05` (and/or `frac_excluded` is high).
  Usable with the fail-safe, at a measured accuracy cost — quantify it.
- **NEGATIVE — not tractable here.** No `tau` reaches `residual_leakage <= 0.05` within the sweep, OR
  the detector is ~chance (`blocked_auc < 0.60`). Content cannot be trusted to construct the closure;
  the trusted-closure precondition stands for content inputs.

Any other pattern -> `AMBIGUOUS`, inspect before concluding.

---

## Honest scope / threats

- Tests whether a **provenance** label is recoverable from **content** — a clean, real instance of
  content-based admissibility, but not every normative rule reduces to topical/provenance signal.
- LSA is lexical; a transformer detector could do better. A NEGATIVE here is therefore "not with a
  credential-free lexical detector," not "impossible in principle." A POSITIVE is strong (even a weak
  detector sufficed).
- The detector is trained on admissibility LABELS. In deployment those labels come from the
  human-verification loop; this experiment asks whether, given labels, the signal generalizes at all.

Artifacts: `experiments/bse_content_admissibility_detection/` and
`validation_reports/bse_content_admissibility_detection_report.md`.
