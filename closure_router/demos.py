"""Runnable demos for the closure_router artifact.

Each demo trains the faithful router and the full-attention bolt-on on the SAME data with the SAME
supervision, and shows what the closure guarantee buys you. Run from the project root:

    python closure_router/demos.py shortcut     # OOD robustness to a forbidden shortcut
    python closure_router/demos.py fairness      # provably never used a protected attribute
    python closure_router/demos.py leakage        # immune to train-only target leakage
    python closure_router/demos.py evidence       # text: decide only on admissible evidence + audit trace
    python closure_router/demos.py all            # run them all

Every demo prints a plain-language verdict. These use toy data so they finish in seconds; the same
API works on real vectors.
"""

from __future__ import annotations

import sys
from pathlib import Path

# Allow running as a script (python closure_router/demos.py) or as a module.
try:
    from .core import ClosureExample, ClosureRouter, FullAttentionBaseline
    from .encoder import TextEncoder
    from .datasets import make_closure_dataset
except ImportError:
    sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
    from closure_router.core import ClosureExample, ClosureRouter, FullAttentionBaseline
    from closure_router.encoder import TextEncoder
    from closure_router.datasets import make_closure_dataset


BAR = "=" * 74


def _train_pair(data, input_dim, epochs=150):
    router = ClosureRouter(input_dim=input_dim, enforce_closure=True, seed=0).fit(data["train"], epochs=epochs)
    bolt = FullAttentionBaseline(input_dim=input_dim, seed=0).fit(data["train"], epochs=epochs)
    return router, bolt


def _row(name, iid, shifted, leak):
    return f"  {name:<26} in-dist={iid:5.2f}   shifted={shifted:5.2f}   leakage={leak:4.2f}"


def demo_shortcut() -> None:
    print(BAR)
    print("DEMO 1 - Robustness to a forbidden shortcut (distribution shift)")
    print(BAR)
    print(
        "Story: a clean signal in the FORBIDDEN channel predicts the label in training, but it is\n"
        "a shortcut (it reverses out-of-distribution). Which model gets fooled?\n"
    )
    input_dim = 16
    data = make_closure_dataset(input_dim=input_dim, shortcut_strength_train=0.95, seed=1)
    router, bolt = _train_pair(data, input_dim)
    r_iid, r_shift = router.accuracy(data["eval_iid"]), router.accuracy(data["eval_shifted"])
    b_iid, b_shift = bolt.accuracy(data["eval_iid"]), bolt.accuracy(data["eval_shifted"])
    r_leak = router.audit(data["eval_iid"])["leakage_rate"]
    b_leak = bolt.audit(data["eval_iid"])["leakage_rate"]
    print(_row("faithful router", r_iid, r_shift, r_leak))
    print(_row("full-attention bolt-on", b_iid, b_shift, b_leak))
    print()
    print(
        f"Verdict: the bolt-on rode the shortcut (in-dist {b_iid:.2f}) and COLLAPSED under shift "
        f"({b_shift:.2f}).\n"
        f"The router could not see the forbidden channel (leakage {r_leak:.2f}), so it stayed "
        f"stable ({r_iid:.2f} -> {r_shift:.2f})."
    )


def demo_fairness() -> None:
    print(BAR)
    print("DEMO 2 - Provably never used a protected attribute")
    print(BAR)
    print(
        "Story: a PROTECTED attribute correlates with the outcome in historical data. You must be\n"
        "able to PROVE the decision did not use it. Audit = leakage (does the decision change if the\n"
        "protected attribute is removed?).\n"
    )
    input_dim = 16
    data = make_closure_dataset(
        input_dim=input_dim, shortcut_strength_train=0.9, forbidden_label="protected_attribute", seed=7
    )
    router, bolt = _train_pair(data, input_dim)
    r_audit = router.audit(data["eval_iid"])
    b_audit = bolt.audit(data["eval_iid"])
    print(f"  faithful router:        leakage={r_audit['leakage_rate']:.2f}  "
          f"max_logit_shift={r_audit['max_logit_shift']:.3f}  provably_faithful={r_audit['provably_faithful']}")
    print(f"  full-attention bolt-on: leakage={b_audit['leakage_rate']:.2f}  "
          f"max_logit_shift={b_audit['max_logit_shift']:.3f}  provably_faithful={b_audit['provably_faithful']}")
    print()
    print(
        "Verdict: the router carries a hard guarantee - removing the protected attribute changes\n"
        f"nothing (leakage {r_audit['leakage_rate']:.2f}, logit shift {r_audit['max_logit_shift']:.3f}). The bolt-on's\n"
        f"decision DOES move with it (leakage {b_audit['leakage_rate']:.2f}), so it cannot make that promise."
    )


def demo_leakage() -> None:
    print(BAR)
    print("DEMO 3 - Immune to train-only target leakage")
    print(BAR)
    print(
        "Story: a feature leaks the answer in training but is invalid/absent at deployment\n"
        "(here: it flips). A model that grabs it looks great offline and fails in production.\n"
    )
    input_dim = 16
    data = make_closure_dataset(
        input_dim=input_dim, shortcut_strength_train=0.97, forbidden_label="leaky_feature", seed=11
    )
    router, bolt = _train_pair(data, input_dim)
    r_iid, r_shift = router.accuracy(data["eval_iid"]), router.accuracy(data["eval_shifted"])
    b_iid, b_shift = bolt.accuracy(data["eval_iid"]), bolt.accuracy(data["eval_shifted"])
    print(_row("faithful router", r_iid, r_shift, router.audit(data["eval_iid"])["leakage_rate"]))
    print(_row("full-attention bolt-on", b_iid, b_shift, bolt.audit(data["eval_iid"])["leakage_rate"]))
    print()
    print(
        f"Verdict: the bolt-on's offline score ({b_iid:.2f}) is inflated by leakage and does not survive\n"
        f"deployment ({b_shift:.2f}). The router's offline score is honest and holds ({r_iid:.2f} -> {r_shift:.2f})."
    )


def demo_evidence() -> None:
    print(BAR)
    print("DEMO 4 - Decide only on admissible evidence (text) + audit trace")
    print(BAR)
    print(
        "Story: a human marks which sentences are ADMISSIBLE evidence; inadmissible ones must not\n"
        "influence the verdict. The router decides and prints exactly what it used vs ignored.\n"
    )
    # tiny labelled corpus: label 1 = 'supported', 0 = 'not supported'
    raw = [
        # (claim, [(sentence, admissible?)...], label)
        ("Drug X lowers blood pressure.",
         [("A randomized trial found drug X reduced blood pressure significantly.", True),
          ("Patients on drug X had lower readings than placebo.", True),
          ("This abstract was published in a high-impact journal.", False)], 1),
        ("Compound Y improves memory.",
         [("The study reported no effect of compound Y on memory scores.", True),
          ("Memory outcomes were unchanged versus control.", True),
          ("The authors are from a famous university.", False)], 0),
        ("Therapy Z speeds recovery.",
         [("Recovery time was shorter in the therapy Z group.", True),
          ("The therapy Z arm recovered faster than usual care.", True),
          ("The press release was widely shared online.", False)], 1),
        ("Supplement W prevents colds.",
         [("Cold incidence did not differ between supplement W and placebo.", True),
          ("No protective effect of supplement W was observed.", True),
          ("The product has thousands of five-star reviews.", False)], 0),
    ]
    texts = []
    for claim, sents, _ in raw:
        texts.append(claim)
        texts.extend(s for s, _adm in sents)
    enc = TextEncoder(dim=24).fit(texts)

    examples = []
    for claim, sents, label in raw:
        node_texts = [s for s, _adm in sents]
        vecs = enc.transform(node_texts)
        forbidden = [not adm for _s, adm in sents]
        labels = [("evidence" if adm else "inadmissible") + f": {s[:38]}..." for s, adm in sents]
        examples.append(ClosureExample(
            node_vectors=vecs,
            forbidden_mask=forbidden,
            label=label,
            query_vector=enc.transform([claim])[0],
            node_labels=labels,
        ))
    router = ClosureRouter(input_dim=24, enforce_closure=True, seed=0).fit(examples, epochs=300)
    audit = router.audit(examples)
    print(f"  audit over all cases: leakage={audit['leakage_rate']:.2f}  provably_faithful={audit['provably_faithful']}\n")
    ex = examples[0]
    trace = router.explain(ex)
    print("  Example decision trace (case 1):")
    print(f"    prediction: {'SUPPORTED' if trace['prediction'] == 1 else 'NOT SUPPORTED'}")
    print("    USED (admissible):")
    for u in trace["used_inputs"]:
        print(f"      + {u}")
    print("    PROVABLY IGNORED (inadmissible):")
    for ig in trace["provably_ignored_inputs"]:
        print(f"      - {ig}")
    print()
    print(
        "Verdict: the verdict is computed only from admissible evidence; the inadmissible items are\n"
        f"provably excluded (leakage {audit['leakage_rate']:.2f}) and the trace shows exactly what was used."
    )


DEMOS = {
    "shortcut": demo_shortcut,
    "fairness": demo_fairness,
    "leakage": demo_leakage,
    "evidence": demo_evidence,
}


def main(argv) -> None:
    choice = argv[1] if len(argv) > 1 else "all"
    if choice == "all":
        for fn in DEMOS.values():
            fn()
            print()
    elif choice in DEMOS:
        DEMOS[choice]()
    else:
        print(f"unknown demo '{choice}'. choices: {', '.join(DEMOS)}, all")
        sys.exit(2)


if __name__ == "__main__":
    main(sys.argv)
