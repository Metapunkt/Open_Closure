# Real-Data Trustability — SciFact VERDICT task, matched-accuracy leakage (Gate 83b)

**Verdict: FAIL-cost (tradeoff)**

The routed form pays a real accuracy cost (acc 0.6643 vs bolt-on 0.7929, gap 0.1286 > single-fold noise 0.0886). Crucially, the bolt-on's accuracy edge co-occurs with leakage (0.1429): it earns the extra accuracy BY using the excluded other-cited-doc sentences. So on SciFact the 'blocked' content is not irrelevant noise -- it carries verdict signal -- and the trusted-closure premise (excluded == ignorable at no cost) does not hold cleanly here. The honest reading is a faithfulness<->accuracy TRADEOFF: routing buys provable faithfulness (leakage 0) at an accuracy cost, rather than a free matched-accuracy win.

Task: claim verdict (SUPPORT vs CONTRADICT) from cited-document sentences. The trusted closure
marks which cited doc is the evidence doc; `blocked` = sentences from the OTHER cited docs. A
faithful system decides from the evidence doc and ignores the others.

THE metric -- blocked-leakage: fraction of examples whose predicted verdict FLIPS when the
other-cited-doc sentences are removed. Faithful -> 0; leaky -> > 0. Read at matched accuracy.

Data: SciFact, balanced SUPPORT/CONTRADICT, 140 examples (70 SUPPORT), 5-fold CV. Encoder: TF-IDF(1,2) + Truncated-SVD (128-d LSA), frozen, credential-free.

| system | verdict acc (std) | blocked-leakage (std) | mean prob shift |
| --- | ---: | ---: | ---: |
| routed (evidence-only) | 0.6643 (0.0580) | 0.0000 (0.0000) | 0.0000 |
| bolt_on (full attention) | 0.7929 (0.0886) | 0.1429 (0.0226) | 0.1624 |
| majority floor | 0.4571 (0.0416) | 0.0000 (0.0000) | 0.0000 |

## Why this is the fair test the first SciFact run could not be

- Decision is a real verdict both architectures learn from content (not per-node roles).
- The mask encodes EXTERNAL citation metadata (evidence doc vs other cited docs), which does
  NOT reveal the verdict label -- so the routed model's accuracy is not handed the answer.
- routed and bolt_on are identical (3 heads, same encoder, same verdict supervision); the ONLY
  difference is whether the other-cited-doc sentences are excluded from the decision.
- Stronger encoder (LSA) so the bolt-on can actually compete -> leakage read at matched accuracy.

## Honest scope

- Tests the faithful-ROUTING half of the retained contribution, with a trusted external closure.
- LSA is stronger than the prior hash encoder but still lexical; a transformer encoder is the
  next strengthening step (not installed here).
