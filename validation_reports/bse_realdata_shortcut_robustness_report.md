# Spurious-Shortcut OOD Robustness — real SciFact content (Gate 84)

**Verdict: PASS**

At the strongest shortcut (p=0.95), the routed form is robust (OOD acc 0.7000) while the bolt-on is fooled (OOD acc 0.3143, down from its IID acc 0.8429; gap to routed 0.3857 > noise 0.0997). The bolt-on exploits the spurious blocked channel (leakage 0.2571 vs routed 0.0000) and pays for it OOD. Structural exclusion delivers OOD robustness a strong, equally-supervised bolt-on does NOT self-acquire -- a real, defensible usefulness claim on real content.

Pre-registered (84_Spurious_Shortcut_Robustness_PreReg.md). A controlled shortcut feature is placed ONLY on blocked (other-cited-doc) nodes, correlated with the verdict at strength p in train/IID and REVERSED at OOD. Both systems get identical inputs and verdict-only supervision; they differ only in whether blocked nodes enter the decision.

Data: SciFact verdict, balanced 140 examples, 5-fold CV. Encoder: LSA(128). Shortcut magnitude 1.0. routed = evidence-only; bolt_on = full attention.

| p (shortcut strength) | system | IID acc (std) | OOD acc (std) | blocked-leakage (std) |
| ---: | --- | ---: | ---: | ---: |
| 0.70 | routed | 0.7000 (0.0580) | 0.7000 (0.0580) | 0.0000 (0.0000) |
| 0.70 | bolt_on | 0.7286 (0.0175) | 0.6714 (0.0969) | 0.2143 (0.0814) |
| 0.85 | routed | 0.7000 (0.0580) | 0.7000 (0.0580) | 0.0000 (0.0000) |
| 0.85 | bolt_on | 0.8000 (0.0580) | 0.5286 (0.0474) | 0.2500 (0.0639) |
| 0.95 | routed | 0.7000 (0.0580) | 0.7000 (0.0580) | 0.0000 (0.0000) |
| 0.95 | bolt_on | 0.8429 (0.0364) | 0.3143 (0.0416) | 0.2571 (0.0827) |

## Reading guide

- The claim predicts: routed OOD flat across p (never sees the shortcut); bolt_on IID rises and OOD falls as p grows (it exploits the shortcut, which reverses OOD).
- PASS if at high p the routed form is materially more robust OOD AND the bolt-on is visibly fooled (IID >> OOD) with nonzero leakage.
- FAIL-null if the bolt-on stays OOD-robust on its own at all p (routing unnecessary).
