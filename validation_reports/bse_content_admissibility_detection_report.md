# Content-based admissibility detection — SciFact (Gate 86)

**Verdict: NEGATIVE**

The content-only detector is genuinely INFORMATIVE (blocked AUC 0.7787, well above chance) -- yet that is NOT enough. No threshold drives residual leakage to <= 0.05: the floor is 0.1044 (at tau=0.50, blocked recall 0.77). Faithfulness is a HARD per-item constraint, so it degrades to the detector's RECALL: every missed block leaves truly-inadmissible content in the allowed set, and even ~80-90% recall leaves ~10%+ of decisions provably leaky. Pushing recall up by over-excluding instead makes the thinned decision brittle (leakage rises again) and costs accuracy. A soft, probabilistic content detector cannot supply a hard faithfulness guarantee; the trusted-closure precondition (reliable signal: schema or provenance) stands for content inputs. This is the precise, real-data statement of the open frontier -- and the reason content-construction is hard.

## Question

Can `blocked` (admissibility) be decided from CONTENT alone well enough that the CONSTRUCTED
closure is trustworthy? The detector sees only sentence text + claim (no provenance) and must
predict the provenance-grounded admissibility label. We then feed the verdict router the
PREDICTED mask and measure residual leakage vs the GOLD mask. (Pre-reg: 86_..._PreReg.md.)

Data: SciFact, balanced SUPPORT/CONTRADICT, 140 examples (70 SUPPORT), 5-fold CV. Encoder: TF-IDF(1,2)+LSA (128-d), frozen, credential-free. Detector: logistic regression on [sentence emb | |sentence-claim|].

## References (mask the router consumes)

| mask | verdict acc | residual leakage |
| --- | ---: | ---: |
| gold (trusted closure) | 0.6786 (+-0.0678) | 0.0000 (by construction) |
| none (allow all) | 0.7214 | 0.1000 |
| majority floor | 0.4571 | - |

Detector blocked-class AUC: **0.7787**  (blocked base rate 0.3940).

## Constructed-closure sweep (block iff p_block >= tau; low tau = aggressive fail-safe)

| tau | verdict acc | residual leakage | frac excluded | blocked recall | blocked prec |
| ---: | ---: | ---: | ---: | ---: | ---: |
| 0.30 | 0.6429 (+-0.0553) | 0.2907 (+-0.0940) | 0.7002 | 0.9375 | 0.5251 |
| 0.40 | 0.6643 (+-0.0580) | 0.1227 (+-0.0770) | 0.5943 | 0.8751 | 0.5740 |
| 0.50 | 0.7000 (+-0.0580) | 0.1044 (+-0.0904) | 0.4907 | 0.7717 | 0.6084 |
| 0.60 | 0.7429 (+-0.0693) | 0.1244 (+-0.0507) | 0.3693 | 0.6002 | 0.6210 |
| 0.70 | 0.7357 (+-0.0429) | 0.1055 (+-0.0368) | 0.1971 | 0.3501 | 0.6735 |

## How to read it

- `gold` is the faithful reference (leakage 0 because truly-blocked content is excluded).
- `none` shows how much verdict signal the blocked content carries (if its acc > gold, the
  excluded sentences are informative — the 83b tradeoff — and over-excluding them costs).
- The sweep is the real test: a usable operating point needs LOW residual leakage WITHOUT
  collapsing accuracy. Driving leakage down by excluding almost everything is not a win.

## Honest scope

- Tests whether a PROVENANCE label is recoverable from CONTENT — a clean real instance, not
  every normative rule. LSA is lexical; a transformer detector might do better, so a NEGATIVE
  is 'not with a credential-free lexical detector', and a POSITIVE is strong.
- The detector is trained on admissibility labels; in deployment those come from the
  human-verification loop. This asks whether the signal generalizes at all.
