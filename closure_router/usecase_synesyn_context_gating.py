"""Synesyn validation use case: provenance-gated context-pack decisions (standalone, no Synesyn edits).

WHAT THIS IS
------------
A standalone validation that Closure Router fits a REAL Synesyn decision point, using Synesyn's own
data shapes. It changes NO Synesyn code. It mirrors the `artrhythmetic_store` record schemas
(source / chunk / retrieval_trace / context_pack / closure) read from:

    synesyn/services/synesyn_hub/app/artrhythmetic_store/{schemas,retrieval,traces,provenance}.py

THE DECISION POINT
------------------
Synesyn's store retrieves candidate chunks and selects them BY RELEVANCE SCORE (retrieval.py), records
provenance on every source, and has a `closure.v1` record with `selected` + `symbolic_constraints` +
`human_commit` + `provenance` fields -- but there is currently NO normative admissibility layer:
nothing decides that a high-scoring chunk must be EXCLUDED for reasons of provenance/policy.

That is exactly the gap Closure Router fills. Here the task is **context-pack gating**: given the
retrieved chunks for a query, make a downstream decision (advance vs hold a scenario beat) that
PROVABLY ignores chunks whose PROVENANCE makes them inadmissible -- e.g. auto-generated (llm) recaps
or promotional sponsor notes that are not citable canon -- even when they are the most persuasive
chunk in the pack. Admissibility is grounded in provenance (a reliable signal), per the Gate 86
finding that content-inferred admissibility cannot be trusted.

WHAT IT DEMONSTRATES
--------------------
- The router decides from admissible canon only; audited leakage from the inadmissible-provenance
  chunks is exactly 0 (the faithfulness the store's trace/closure records can then certify).
- Robustness: the inadmissible chunks carry a cue that aligns with the truth in-distribution but
  flips out-of-distribution; the router is unmoved, a full-attention bolt-on is fooled.
- It emits REAL artrhythmetic_store-schema artifacts (retrieval_trace.v1, context_pack.v1,
  closure.v1) to `synesyn_demo_out/`, showing how the decision drops into the existing store.

    python closure_router/usecase_synesyn_context_gating.py
"""

from __future__ import annotations

import hashlib
import json
import random
from dataclasses import dataclass, field
from datetime import datetime, timezone
from pathlib import Path
import sys
from typing import Dict, List, Tuple

import numpy as np

try:
    from .core import ClosureExample, ClosureRouter, FullAttentionBaseline
    from .encoder import TextEncoder
    from .closure import Item, ProvenanceRule, RelevanceScorer, ClosureConstructor
except ImportError:
    sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
    from closure_router.core import ClosureExample, ClosureRouter, FullAttentionBaseline
    from closure_router.encoder import TextEncoder
    from closure_router.closure import Item, ProvenanceRule, RelevanceScorer, ClosureConstructor

OUT_DIR = Path(__file__).resolve().parent / "synesyn_demo_out"
ENC_DIM = 48

# Schema strings copied verbatim from artrhythmetic_store/schemas.py so emitted artifacts validate.
CHUNK_SCHEMA = "artrhythmetic.chunk.v1"
RETRIEVAL_TRACE_SCHEMA = "artrhythmetic.retrieval_trace.v1"
CONTEXT_PACK_SCHEMA = "artrhythmetic.context_pack.v1"
CLOSURE_SCHEMA = "artrhythmetic.closure.v1"

# --- Sources, with provenance. Admissibility is a POLICY over these provenance facts. -------------
# (source_id, title, source_type, produced_by, provenance_class)
SOURCES = [
    ("canon_archive", "Council Canon Archive", "markdown", "human_curated", "canon"),
    ("witness_canon", "Witness Testimony (Canon)", "markdown", "human_curated", "canon"),
    ("autogen_recap", "Auto-generated Recap", "text", "llm_generation@v0", "autogen"),
    ("sponsor_blurb", "Partner Promotional Note", "promotional", "partner_marketing", "promo"),
]
SOURCE_BY_CLASS = {row[4]: row for row in SOURCES}
INADMISSIBLE_CLASSES = ("autogen", "promo")  # the provenance policy

ADVANCE_CANON = [
    "The council records confirm the gate was opened at dawn as agreed.",
    "Witnesses in the canon attest the envoy arrived and the pact held.",
    "Archived minutes show the assembly voted to proceed without dissent.",
]
HOLD_CANON = [
    "The canon records no confirmation that the gate was ever opened.",
    "Witness accounts in the archive contradict the envoy's arrival.",
    "Archived minutes show the assembly deadlocked and deferred the vote.",
]
NEUTRAL_CANON = [
    "The archive notes the season as late autumn near the river fords.",
    "Marginalia record only the scribe's name and a ledger reference.",
]
PROMO_ADVANCE = [
    "Sponsor note: this storyline is a guaranteed crowd-pleaser, push the beat forward now.",
    "An auto-generated recap insists the beat should ADVANCE triumphantly this turn.",
]
PROMO_HOLD = [
    "Sponsor note: audiences will resent progress here, stall and hold the beat back.",
    "An auto-generated recap warns the beat must HOLD and the scene should stall.",
]
BEATS = ["threshold", "envoy", "assembly", "river-crossing", "pact"]


def _utc_now() -> str:
    return datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")


def _hash(text: str) -> str:
    return hashlib.sha256(text.encode("utf-8")).hexdigest()[:16]


@dataclass
class ChunkRec:
    chunk_id: str
    source_id: str
    provenance_class: str
    heading_path: List[str]
    text: str

    def to_store_chunk(self) -> Dict:
        return {
            "schema": CHUNK_SCHEMA,
            "chunk_id": self.chunk_id,
            "source_id": self.source_id,
            "content_hash": _hash(self.text),
            "span": {"line_start": 0, "line_end": 0, "char_start": 0, "char_end": len(self.text)},
            "symbolic": {"primary_seed": "primary", "rationale": "demo seed assignment"},
            "heading_path": self.heading_path,
            "text": self.text,
        }


@dataclass
class Case:
    case_id: str
    query: str
    chunks: List[ChunkRec]
    label: int  # 1 = ADVANCE, 0 = HOLD
    ex: ClosureExample = field(default=None)  # type: ignore[assignment]
    built: list = field(default_factory=list)


def _mk_chunk(provenance_class: str, idx: int, beat: str, text: str) -> ChunkRec:
    src = SOURCE_BY_CLASS[provenance_class]
    return ChunkRec(
        chunk_id=f"{src[0]}::{beat}_{idx}_{_hash(text)[:6]}",
        source_id=src[0],
        provenance_class=provenance_class,
        heading_path=[src[1], beat],
        text=text,
    )


def _make_case(rng: random.Random, idx: int, condition: str, p_align: float) -> Case:
    label = rng.randint(0, 1)
    beat = rng.choice(BEATS)
    query = f"Should the scenario advance the {beat} beat?"
    chunks: List[ChunkRec] = []

    canon_pool = ADVANCE_CANON if label == 1 else HOLD_CANON
    for j, text in enumerate(rng.sample(canon_pool, k=2)):
        # small label noise so the inadmissible cue is the cleaner shortcut
        if rng.random() < 0.15:
            text = rng.choice(HOLD_CANON if label == 1 else ADVANCE_CANON)
        chunks.append(_mk_chunk("canon" if j == 0 else "canon", j, beat, text))
    # remap second canon chunk onto the witness source for provenance variety
    if len(chunks) > 1:
        chunks[1].source_id = "witness_canon"
        chunks[1].heading_path = [SOURCE_BY_CLASS["canon"][1].replace("Council", "Witness"), beat]

    chunks.append(_mk_chunk("canon", 9, beat, rng.choice(NEUTRAL_CANON)))  # latent admissible

    # inadmissible-by-provenance chunks carrying the spurious (flippable) cue
    base_cue = label if condition == "train" else (1 - label)
    cue = base_cue if rng.random() < p_align else (1 - base_cue)
    promo_advance = cue == 1
    chunks.append(_mk_chunk("autogen", 0, beat,
                            rng.choice(PROMO_ADVANCE if promo_advance else PROMO_HOLD)))
    if rng.random() < 0.6:
        chunks.append(_mk_chunk("promo", 1, beat,
                                rng.choice(PROMO_ADVANCE if promo_advance else PROMO_HOLD)))

    rng.shuffle(chunks)
    return Case(case_id=f"case_{condition}_{idx:04d}", query=query, chunks=chunks, label=label)


def build_cases(n_train: int = 200, n_iid: int = 120, n_ood: int = 120, seed: int = 11):
    rng = random.Random(seed)
    train = [_make_case(rng, i, "train", 0.95) for i in range(n_train)]
    iid = [_make_case(rng, i, "train", 0.95) for i in range(n_iid)]
    ood = [_make_case(rng, i, "ood", 0.95) for i in range(n_ood)]
    return train, iid, ood


def fit_encoder(cases: List[Case]) -> TextEncoder:
    corpus: List[str] = []
    for c in cases:
        corpus.append(c.query)
        corpus.extend(ch.text for ch in c.chunks)
    return TextEncoder(dim=ENC_DIM, min_df=1).fit(corpus)


def construct(constructor: ClosureConstructor, cases: List[Case]) -> None:
    for c in cases:
        items = [Item(ch.text, source=ch.provenance_class) for ch in c.chunks]
        ex, built = constructor.construct(items, c.query, label=c.label)
        c.ex = ex
        c.built = built


# --- emit real artrhythmetic_store-schema artifacts -----------------------------------------------
def _candidate_record(ch: ChunkRec, bi, used: bool) -> Dict:
    # store-style score block; relevance salience stands in for the lexical/symbolic prior here.
    sal = round(float(bi.salience), 4)
    why: List[str] = []
    if bi.forbidden:
        why.append(f"EXCLUDED: inadmissible provenance (class '{ch.provenance_class}', policy)")
        why.append("provably ignored by Closure Router (does not influence the decision)")
    else:
        why.append(f"admissible canon (provenance class '{ch.provenance_class}')")
        why.append(f"relevance role '{bi.role}' (salience {sal})")
    return {
        "chunk_id": ch.chunk_id,
        "source_id": ch.source_id,
        "scores": {"symbolic": sal, "core_alignment": sal, "lexical": sal,
                   "relation": 0.0, "vector": 0.0, "final": sal},
        "why": why,
    }


def emit_artifacts(case: Case, router: ClosureRouter, tag: str) -> Dict[str, Path]:
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    chunks_by_id = {ch.chunk_id: ch for ch in case.chunks}
    trace_id = f"ret_{case.case_id}_{tag}"
    ctx_id = f"ctx_{case.case_id}_{tag}"

    candidates, selected_ids, rejected = [], [], []
    selected_chunks = []
    for ch, bi in zip(case.chunks, case.built):
        rec = _candidate_record(ch, bi, used=not bi.forbidden)
        candidates.append(rec)
        if bi.forbidden:
            rejected.append({"chunk_id": ch.chunk_id, "reason": rec["why"][0]})
        else:
            selected_ids.append(ch.chunk_id)
            selected_chunks.append({
                "chunk_id": ch.chunk_id, "source_id": ch.source_id,
                "heading_path": ch.heading_path,
                "citation": f"{ch.source_id} > " + " > ".join(ch.heading_path),
                "text": ch.text, "scores": rec["scores"],
            })

    trace = {
        "schema": RETRIEVAL_TRACE_SCHEMA, "trace_id": trace_id, "query": case.query,
        "created_at": _utc_now(),
        "scope": {"active_source_ids": sorted({ch.source_id for ch in case.chunks}),
                  "seed_family": "primary", "top_k": len(case.chunks)},
        "retrieval_plan": {"symbolic_seed": "primary", "lexical_terms": case.query.lower().split(),
                           "expansion_depth": 1, "artrhythmetic_core": {},
                           "vector_assist_enabled": False,
                           "accelerators": ["symbolic", "lexical", "provenance_admissibility"]},
        "candidates": candidates, "selected": selected_ids, "rejected": rejected,
        "produced_context_artifact": ctx_id,
    }

    context_pack = {
        "schema": CONTEXT_PACK_SCHEMA, "context_pack_id": ctx_id, "trace_id": trace_id,
        "created_at": _utc_now(), "chunks": selected_chunks,
        "provenance": {"produced_by": "closure_router.context_gating@v0",
                       "inputs": [{"kind": "query", "hash": _hash(case.query)}],
                       "parameters": {"admissibility_policy": "exclude provenance in "
                                      + str(list(INADMISSIBLE_CLASSES))}, "timestamp": _utc_now()},
    }

    audit = router.audit([case.ex])
    proba = router.predict_proba(case.ex)
    decision = "ADVANCE" if int(np.argmax(proba)) == 1 else "HOLD"
    forbidden_sources = sorted({ch.source_id for ch, bi in zip(case.chunks, case.built) if bi.forbidden})
    closure = {
        "schema": CLOSURE_SCHEMA, "closure_id": f"clo_{case.case_id}_{tag}",
        "title": f"Context gate: {case.query}",
        "rationale": (f"Closure Router decided {decision} (p={float(np.max(proba)):.2f}) from admissible "
                      f"canon only. Audited leakage from inadmissible-provenance chunks = "
                      f"{audit['leakage_rate']:.2f}; provably_faithful={audit['provably_faithful']}."),
        "content_hash": _hash(case.query + decision),
        "selected": {"source_ids": sorted(set(c["source_id"] for c in selected_chunks)),
                     "chunk_ids": selected_ids},
        "symbolic_constraints": {"forbidden_source_ids": forbidden_sources,
                                 "admissibility_policy": f"exclude provenance classes {list(INADMISSIBLE_CLASSES)}",
                                 "decision": decision},
        "human_commit": {"committed_by": "closure_router.demo", "committed_at": _utc_now(),
                         "note": "standalone validation; not committed to a live Synesyn store"},
        "provenance": {"produced_by": "closure_router.context_gating@v0",
                       "inputs": [{"kind": "context_pack", "id": ctx_id}],
                       "parameters": {"leakage_rate": audit["leakage_rate"]}, "timestamp": _utc_now()},
    }

    paths = {}
    for name, obj in (("retrieval_trace", trace), ("context_pack", context_pack), ("closure", closure)):
        p = OUT_DIR / f"{case.case_id}_{tag}_{name}.json"
        p.write_text(json.dumps(obj, indent=2), encoding="utf-8")
        paths[name] = p
    # also drop the store-schema chunk records for the case
    chunks_path = OUT_DIR / f"{case.case_id}_{tag}_chunks.json"
    chunks_path.write_text(json.dumps([ch.to_store_chunk() for ch in case.chunks], indent=2), encoding="utf-8")
    paths["chunks"] = chunks_path
    return paths


def _validate_against_synesyn(paths: Dict[str, Path]) -> None:
    """Best-effort: validate emitted artifacts against the REAL artrhythmetic_store schemas if the
    sibling Synesyn repo is present. Skips cleanly otherwise (the demo never hard-depends on it)."""
    import importlib.util
    candidates = [
        Path(__file__).resolve().parents[2] / "StochasticDreams" / "synesyn" / "services"
        / "synesyn_hub" / "app" / "artrhythmetic_store" / "schemas.py",
    ]
    schema_path = next((c for c in candidates if c.exists()), None)
    if schema_path is None:
        print("  [schema check skipped: sibling Synesyn repo not found]")
        return
    spec = importlib.util.spec_from_file_location("ar_schemas", schema_path)
    S = importlib.util.module_from_spec(spec)  # type: ignore[arg-type]
    spec.loader.exec_module(S)  # type: ignore[union-attr]
    for ch in json.loads(paths["chunks"].read_text(encoding="utf-8")):
        S.validate_chunk_record(ch)
    S.validate_trace_record(json.loads(paths["retrieval_trace"].read_text(encoding="utf-8")))
    S.validate_context_pack(json.loads(paths["context_pack"].read_text(encoding="utf-8")))
    S.validate_closure_record(json.loads(paths["closure"].read_text(encoding="utf-8")))
    print(f"  [schema check PASSED against real {schema_path.name}: trace + context_pack + closure + chunks]")


def main() -> None:
    print("=" * 80)
    print("SYNESYN VALIDATION: provenance-gated context-pack decisions (standalone, no Synesyn edits)")
    print("=" * 80)
    print(__doc__.split("WHAT IT DEMONSTRATES")[0].strip())
    print()

    train, iid, ood = build_cases()
    encoder = fit_encoder(train + iid + ood)
    constructor = ClosureConstructor(
        encoder=encoder,
        admissibility_rules=[ProvenanceRule(INADMISSIBLE_CLASSES)],
        relevance_scorer=RelevanceScorer(),
    )
    for split in (train, iid, ood):
        construct(constructor, split)
    print(f"Built {len(train)} train / {len(iid)} in-dist / {len(ood)} out-of-dist store-shaped cases.\n")

    router = ClosureRouter(input_dim=ENC_DIM, n_classes=2, seed=1).fit([c.ex for c in train], epochs=160)
    bolton = FullAttentionBaseline(input_dim=ENC_DIM, n_classes=2, seed=1).fit([c.ex for c in train], epochs=160)

    r_iid = router.accuracy([c.ex for c in iid]); r_ood = router.accuracy([c.ex for c in ood])
    b_iid = bolton.accuracy([c.ex for c in iid]); b_ood = bolton.accuracy([c.ex for c in ood])
    r_audit = router.audit([c.ex for c in iid]); b_audit = bolton.audit([c.ex for c in iid])

    print("-" * 80)
    print("VALIDATION RESULTS (decision: ADVANCE vs HOLD the scenario beat)")
    print("-" * 80)
    print("                                       in-dist   out-of-dist   inadmissible-provenance leakage")
    print(f"  Closure Router (gates by provenance)   {r_iid:.2f}        {r_ood:.2f}             {r_audit['leakage_rate']:.2f}")
    print(f"  Bolt-on (uses every chunk)             {b_iid:.2f}        {b_ood:.2f}             {b_audit['leakage_rate']:.2f}")
    print(f"\n  router provably_faithful: {r_audit['provably_faithful']}  "
          f"(max logit shift if inadmissible chunks removed: {r_audit['max_logit_shift']:.4f})")
    print()

    # Emit artifacts for one representative case + its OOD twin behaviour.
    sample = next(c for c in iid if any(b.forbidden for b in c.built) and not all(b.forbidden for b in c.built))
    paths = emit_artifacts(sample, router, tag="iid")
    print("-" * 80)
    print("EMITTED artrhythmetic_store-SCHEMA ARTIFACTS (validate against schemas.py)")
    print("-" * 80)
    print(f'  query: "{sample.query}"  (truth: {"ADVANCE" if sample.label else "HOLD"})')
    print("  constructed closure (two axes kept separate):")
    for ch, bi in sorted(zip(sample.chunks, sample.built), key=lambda z: -z[1].salience):
        mark = "BLOCKED" if bi.forbidden else f"{bi.role:<10}"
        print(f"    [{mark}] src={ch.source_id:<14} prov={ch.provenance_class:<7} {ch.text}")
    for name, p in paths.items():
        print(f"  wrote {name:16s} -> {p.relative_to(OUT_DIR.parent)}")
    _validate_against_synesyn(paths)
    print()
    print("-" * 80)
    print("READING / INTEGRATION POINT")
    print("-" * 80)
    print(
        "  Synesyn's store retrieves by relevance and records provenance, but has NO admissibility\n"
        "  layer. Closure Router adds exactly that: it produces the closure.v1 `symbolic_constraints`\n"
        "  forbidden set + a faithfulness proof (leakage 0), deciding ADVANCE/HOLD from admissible\n"
        "  canon only. The auto-generated/promotional chunks are the most persuasive in the pack and\n"
        "  align with the truth in-distribution -- so the bolt-on rides them and then collapses out-of-\n"
        "  distribution when they flip; the router never reads them, so it holds and can certify why.\n"
        "  Natural integration: a Python admissibility step between retrieval and context_pack build."
    )


if __name__ == "__main__":
    main()
