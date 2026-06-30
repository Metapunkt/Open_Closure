# 87 — Synesyn validation: provenance-gated context-pack decisions (standalone)

**Status:** RUN — **PASS (standalone validation).** This is option #3 from the post-Gate-86 plan
("production-test the strong path"), executed as a **validation test with no permanent Synesyn
changes** — the form the user chose. It demonstrates Closure Router on a real Synesyn decision point,
using Synesyn's own `artrhythmetic_store` record schemas, and the emitted artifacts validate against
Synesyn's real validator code.

Artifact: `closure_router/usecase_synesyn_context_gating.py`. Emitted records:
`closure_router/synesyn_demo_out/`.

---

## Why Synesyn, and where exactly it plugs in

Grokking `synesyn/services/synesyn_hub/app/artrhythmetic_store/` made the fit obvious — and it is the
*right* fit per Gate 86 (admissibility must rest on a **reliable signal**, here **provenance**):

- **It is Python**, same runtime as Closure Router — no cross-language bridge needed.
- The store already records **`provenance`** on every `source.json` (`produced_by`, `inputs`, …) and
  every chunk carries a `source_id`. A reliable admissibility signal is therefore already present.
- The store's `retrieval.py` selects chunks **purely by relevance score**, and `traces.py` records
  `candidates / selected / rejected / why`. There is **no normative admissibility layer**: nothing
  decides that a high-scoring chunk must be *excluded* for policy reasons.
- The `closure.v1` record already has the fields a forbidden set belongs in: `selected`,
  `symbolic_constraints`, `human_commit`, `provenance` — but nothing populates a forbidden set today.

**The gap = exactly what Closure Router provides.** The natural integration point is a Python
admissibility step **between retrieval and context-pack build**: given the retrieved chunks, decide
the downstream answer while **provably ignoring inadmissible-provenance chunks**, and write the
forbidden set + faithfulness proof into the `closure.v1` record. `audit()`/`explain()` map almost
1:1 onto the trace's `selected/rejected/why`.

### Integration recipe (opt-in; NOT done here)

A bounded, reversible change inside `artrhythmetic_store`, sitting between `retrieval.sort_candidates`
and `traces.build_context_pack`:

1. **Admissibility policy (config, not code).** Add a declarative policy mapping source `provenance`
   facts → admissible/forbidden (e.g. `produced_by` prefix `llm_generation` → forbidden;
   `source_type == "promotional"` → forbidden). This is the only "trust" input and it is human-owned.
2. **Construct the closure.** For the retrieved candidates, build a `ClosureExample`: chunk text →
   vectors (existing embedding or `TextEncoder`), `forbidden_mask` from the policy, `query_vector` from
   the query. (`closure_router.ClosureConstructor` + `ProvenanceRule` already do this.)
3. **Decide + prove.** Run the decision through `ClosureRouter`; call `audit()` to get leakage and the
   `provably_faithful` flag, and `explain()` for the used/ignored trace.
4. **Persist into existing records.** Write `symbolic_constraints.forbidden_source_ids` (+ policy +
   decision) and the leakage proof into the `closure.v1` record; let `build_context_pack` receive only
   the admissible (`selected`) chunks, so forbidden chunks never reach the LLM context.
5. **Fail-safe + human review.** Any source whose provenance is unknown/uncertain defaults to
   forbidden (`uncertain → exclude`), surfaced for human confirmation — never silently admitted.

Runtime retrieval stays deterministic and LLM-free (spec §8.4); the only added decision is the
provably-faithful admissibility gate. Forbidden by relevance is never conflated with forbidden by
policy — only the policy axis is enforced.

## The validation task

Decision: **ADVANCE vs HOLD** a scenario beat, from the chunks retrieved for a query. Some chunks are
inadmissible by a **provenance policy** (not citable canon): auto-generated (`llm_generation@…`)
recaps and `promotional` sponsor notes. These are deliberately the **most persuasive** chunks in the
pack, and they carry a cue that **aligns with the truth in-distribution but flips out-of-distribution**
(the Gate 84 spurious-shortcut structure, now in Synesyn clothing). The truthful signal lives only in
the admissible canon.

Data are synthetic but **store-shaped**: real `source.json`/chunk provenance fields, `chunk.v1`
records, and the construction uses the package's two-axis `ClosureConstructor` with a `ProvenanceRule`.

## Results (200 train / 120 in-dist / 120 OOD, 5-source provenance mix)

| system | in-dist acc | OOD acc | inadmissible-provenance leakage |
| --- | ---: | ---: | ---: |
| **Closure Router** (gates by provenance) | 0.85 | **0.81** | **0.00** (`provably_faithful=True`) |
| Bolt-on (uses every chunk) | 0.95 | **0.47** | 0.08 |

- The router decides from admissible canon only; **audited leakage from the inadmissible chunks is
  exactly 0** (max logit shift if they are removed: 0.0000). That is the property the store's
  `closure.v1` / trace records can then *certify*, not just assert.
- The bolt-on rides the persuasive auto-gen/promo chunks to a higher in-distribution score, then
  **collapses out-of-distribution** when the cue flips. Provenance gating is what buys the stability.

## Store-compliant artifacts (self-certifying)

For a sample case the harness emits, and validates against Synesyn's **real**
`artrhythmetic_store/schemas.py` (the run prints `schema check PASSED`):

- `…_retrieval_trace.json` (`artrhythmetic.retrieval_trace.v1`) — candidates with `why`,
  `selected`, `rejected` (each blocked chunk rejected with reason "inadmissible provenance …").
- `…_context_pack.json` (`artrhythmetic.context_pack.v1`) — only admissible chunks become cited
  context for the LLM.
- `…_closure.json` (`artrhythmetic.closure.v1`) — `symbolic_constraints.forbidden_source_ids` =
  the blocked sources, `decision` = ADVANCE/HOLD, and the `rationale`/`provenance` carry the
  leakage-0 faithfulness proof. Example:

```json
"symbolic_constraints": {
  "forbidden_source_ids": ["autogen_recap", "sponsor_blurb"],
  "admissibility_policy": "exclude provenance classes ['autogen', 'promo']",
  "decision": "HOLD"
}
```

## Honest scope

- **No Synesyn code was modified.** This is a standalone harness that mirrors Synesyn's schemas and
  proves compatibility; wiring it in (a sidecar admissibility step) would be a separate, opt-in change.
- Data are synthetic; the point is the *flow and the guarantee on Synesyn-shaped records*, not a claim
  about real ScenSyn content. The relevance axis (selected/complement/latent) is heuristic and
  trace-only; only the provenance admissibility axis is enforced.
- The provenance policy here ("auto-generated / promotional sources are not citable canon") is a
  plausible illustration; a real deployment would define the policy with Synesyn maintainers and tag
  sources accordingly. Crucially, it is grounded in provenance — the regime Gate 86 showed is
  trustworthy — not in content inference.

## Bottom line

Closure Router slots cleanly onto a genuine, currently-unfilled Synesyn decision point, on Synesyn's
own record shapes, delivering the faithfulness guarantee where the store today only records provenance
without enforcing it. This validates the strong path (#3). Next: **#1 consolidate** — bank the
artifact and this validation as the parked deliverable.
