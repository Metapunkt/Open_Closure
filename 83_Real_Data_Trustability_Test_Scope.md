# 83 — Minimal Real-Data Trustability Test (scope + result)

**Status:** IMPLEMENTED — PARTIAL POSITIVE. Experiment `experiments/bse_realdata_trustability_scifact/`, report `validation_reports/bse_realdata_trustability_scifact_report.md`. This was the single experiment defined to move the *overarching* objective (O15, real-data usefulness) rather than refine synthetic interface behavior.

---

## Result (SciFact, 6-fold CV, 90 contradicting claims)

| variant | non-blocked acc (std) | blocked-leakage (std) |
| --- | ---: | ---: |
| routed_ana (trusted closure) | 0.9959 (0.0045) | **0.0000 (0.0000)** |
| graph (structured single-channel) | 0.9936 (0.0040) | 0.0000 (0.0000) |
| bolt_on_full (capacity-matched, unmasked 3-head) | 0.8021 (0.0252) | 0.0439 (0.0981) |
| majority floor | 0.8113 (0.0128) | — |

**Reading.** Given the trusted external closure, routed attention is *structurally faithful* on a REAL author-labelled exclusion structure — removing the excluded sentences provably never changes the decision (leakage exactly 0, every fold). A capacity-matched unmasked bolt-on cannot replicate this: it collapses to the majority floor and shows nonzero, noisy leakage. This corroborates the synthetic notes 18-20 result on real data.

**Two honest caveats** (see report): (1) the routed model's masks are built FROM the gold closure, so its accuracy partly reflects being handed the structure — the intended trusted-closure scenario, but not a fair task-superiority claim; (2) the clean test (leakage at *matched* accuracy vs a strong bolt-on) was not achievable because the bolt-on underfits. Honest grade: **PARTIAL positive, not a knockout.**

**What would strengthen it:** a stronger (non-hash) encoder and a non-saturating real task where a bolt-on can actually reach competitive accuracy, so blocked-leakage can be compared at matched accuracy.

---

## 83b — Fair matched-accuracy follow-up (verdict task + stronger encoder)

**Status:** IMPLEMENTED — FAIL-cost / TRADEOFF (honest negative on the *free* matched-accuracy claim). Experiment `experiments/bse_realdata_trustability_verdict/`, report `validation_reports/bse_realdata_trustability_verdict_report.md`.

This directly addresses the two confounds above:
- **Real decision task:** claim **verdict** (SUPPORT vs CONTRADICT) predicted from cited-document sentences — a graph-level decision both architectures learn from *content*, not per-node role classification.
- **Confound-free mask:** the mask encodes only *external citation metadata* — which cited doc is the evidence doc vs the other cited docs — which does **not** reveal the verdict label. So the routed model is no longer handed the answer.
- **Stronger encoder:** frozen TF-IDF(1,2) + Truncated-SVD (128-d LSA), credential-free, genuinely stronger than the 64-d presence-hash.

| system | verdict acc (std) | blocked-leakage (std) | mean prob shift |
| --- | ---: | ---: | ---: |
| routed (evidence-only) | 0.6643 (0.0580) | **0.0000 (0.0000)** | 0.0000 |
| bolt_on (full attention) | 0.7929 (0.0886) | 0.1429 (0.0226) | 0.1624 |
| majority floor | 0.4571 (0.0416) | — | — |

(SciFact, balanced 70/70 = 140 examples, 5-fold CV.)

**Reading — honest tradeoff, not a free win.** The routed form is *structurally faithful* (leakage exactly 0) but **pays ~13 points of accuracy** (0.664 vs 0.793; gap 0.129 > single-fold noise 0.089). Critically, the bolt-on's accuracy edge **co-occurs with its leakage**: it earns the extra accuracy *by* using the excluded other-cited-doc sentences. So on SciFact the "blocked" content is **not irrelevant noise** — it carries verdict-relevant signal — and the trusted-closure premise (*excluded == ignorable at no cost*) does **not hold cleanly** on this dataset. The result is therefore a faithfulness↔accuracy **tradeoff**: routing buys provable faithfulness at an accuracy cost, rather than the clean matched-accuracy win the first run's caveat hoped for.

**Net of 83 + 83b.** Routed attention delivers *provable* faithfulness on real data in both setups (leakage exactly 0). But (a) when the encoder is weak/task saturates (83), the bolt-on underfits and can't be compared; (b) when the task is a fair learnable verdict (83b), the excluded content turns out to carry signal, so faithfulness costs accuracy. A *clean* "free matched-accuracy faithfulness" win requires a real dataset whose excluded structure is genuinely decision-irrelevant — which neither SciFact configuration provides. That is itself the finding: on these real corpora, exclusions the closure declares "blocked" are not actually inert.

---

## Original scope (for reference)

---

## What this tests, and why it is the right target

After the mechanism-novelty line closed (O14, negative — ANA is a named TPR/VSA + Wang et al. 2020 role-guided masks), the **retained contribution** is *faithful auditability*: a decision routed through a complete external closure (selected / complement / latent / blocked) is faithful and excludes what the closure says to exclude, where a bolt-on auditability recipe is not. Notes 18–20 established this **on synthetic data only**, with a hand-engineered shortcut. Every BSE interface gate (39–82) hardened the *input* side on author-built fixtures; none tested the crown-jewel claim on real data.

So the minimal objective-relevant test is: **does faithful auditability require the routed form on REAL annotated data, at no accuracy cost?**

**Honest scope boundary.** This targets the *faithful-routing* half of the retained contribution. It does **not** test BSE's *bounded-online-generation* half — no off-the-shelf dataset reveals evidence through actions, so that half has no real-data analog yet and is out of scope here. The faithful-routing claim is the one with both (a) a real dataset and (b) the most weight in the objective.

## Data — reuse, do not invent

Both are already wired, credential-free (`torch` + HuggingFace `datasets`), ~90 examples, 6-fold CV:

- **Primary: SciFact** (`experiments/bound_external_scifact/`). It has a **real, author-labelled exclusion structure** — `blocked` = sentences from a *different* cited doc than the evidence doc. This is the genuine real-world analog of the synthetic note-18 "blocked shortcut." This is the dataset the trustability claim actually lives on.
- **Secondary: Climate-FEVER** (`experiments/bound_external_climate/`). Real SUPPORTS/REFUTES/NOT_ENOUGH_INFO with genuine annotator counter-evidence; better for sufficiency/comprehensiveness on REFUTES/NEI, no blocked structure.

Run SciFact first. Climate-FEVER is a confirmation, only if SciFact passes.

## Systems — matched capacity and supervision (anti-circularity is the whole game)

The recurring lesson of this project (O5, O14, notes 18–20): a win only counts if the baseline gets **equal supervision** and the *only* difference is the lever under test.

- **A — routed bounded form** (the claim): decision routed through role-pure channels; `blocked` hard-excluded from attention. (Existing `ana` variant.)
- **B — fair bolt-on baseline** (the null): identical encoder and identical role/evidence supervision, but **full attention over all nodes including blocked**, with a post-hoc role/rationale head. (Existing `graph`/`log` style — it does *not* get the blocked mask, honestly.)
- **Floor:** majority-class. **Ceiling:** oracle-evidence classifier.

Same encoder (corpus-derived hash-vectorizer already in the pipeline), same dim, same folds, same seed grid.

## THE ONE METRIC

**Blocked-leakage at matched accuracy** — the change in the verdict when the `blocked` (non-evidence) nodes are removed at inference:

- A faithful model: blocked-leakage ≈ 0 (it never used the excluded content).
- A leaky bolt-on: blocked-leakage > 0 (it secretly relied on excluded content).

This is the purest single operationalization of "auditable: the decision respects the closure's exclusions," and it is the direct real-data analog of the synthetic note-18 result. It is **reported only when A's verdict accuracy is within CV noise of B's** — faithfulness bought with an accuracy penalty is not the claim.

Secondary (diagnostic, not gating): **comprehensiveness** (Δverdict when `selected` evidence is removed — should be large for a faithful model) and **sufficiency** (verdict preserved on `selected` alone).

## Decision rule

- **PASS — claim survives on real data:** `acc(A) ≈ acc(B)` (within fold noise) AND `blocked-leakage(A) ≈ 0` AND `blocked-leakage(B)` materially > 0. → Faithful auditability genuinely needs the routed form; the retained ANA/BSE contribution is real outside synthetic fixtures. This is a publishable, objective-advancing positive.
- **FAIL-null — no trustability edge:** B matches A's low leakage (the bolt-on is *also* faithful on real data). → The note-18 requiredness does not transfer; honest negative; the retained contribution shrinks to "legible packaging," and the project should pause or pivot.
- **FAIL-cost:** A pays accuracy to get faithfulness. → It's a tradeoff, not free trustability; report as such.

All three outcomes are decisive and worth knowing. There is no "needs another gate" branch.

## Cost / boundary

- One standalone experiment reusing `bound_external_scifact`'s data + encoder. New code is only: (1) the inference-time blocked-removal perturbation eval, (2) the fair bolt-on rationale head, (3) the matched-accuracy gate + report.
- Credential-free (no LLM API; the LLM proposer is a *deployment* concern, separate and not on this path).
- No Synesyn, no Godot, no Store imports. ~90 examples, 6-fold CV, minutes to run.

## Recommendation

This is the only move on the board that advances the *overarching* objective rather than the BSE sub-thread. If you want a real outcome, this is it: one experiment, one metric, three decisive endings. If you'd rather not commit to real data right now, the honest alternative is to **pause** with the faithful synthetic engine as the standing artifact — not to run more synthetic gates.
