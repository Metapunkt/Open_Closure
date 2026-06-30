"""Provenance policy lab: raw text + source tags -> constructed closure.

Run from project root:
    python Learning_Open_Closure/exercises/03_provenance_policy.py
"""

from __future__ import annotations

from pathlib import Path
import sys

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))

from closure_router import (  # noqa: E402
    ClosureConstructor,
    Item,
    ProvenanceRule,
    RelevanceScorer,
    TextEncoder,
)


QUERY = "Should the scenario advance the river crossing beat?"

ITEMS = [
    Item("The canon archive confirms the gate was opened at dawn.", source="canon"),
    Item("Witness testimony says the envoy arrived before sunset.", source="canon"),
    Item("The sponsor note says audiences will love a triumphant advance.", source="promo"),
    Item("An auto-generated recap insists the beat should advance now.", source="autogen"),
    Item("The archive margin notes the weather and the scribe's name.", source="canon"),
]


def show_policy(blocked_sources: list[str]) -> None:
    texts = [QUERY] + [item.text for item in ITEMS]
    encoder = TextEncoder(dim=24).fit(texts)
    constructor = ClosureConstructor(
        encoder=encoder,
        admissibility_rules=[ProvenanceRule(blocked_sources)],
        relevance_scorer=RelevanceScorer(),
    )
    _ex, built = constructor.construct(ITEMS, QUERY)

    print(f"\nPolicy: block sources {blocked_sources}")
    print("-" * 72)
    for item, built_item in zip(ITEMS, built):
        state = "BLOCKED" if built_item.forbidden else built_item.role.upper()
        print(f"{state:<10} source={item.source:<8} salience={built_item.salience:.2f}  {item.text}")


def main() -> None:
    print("Provenance policy lab")
    print("---------------------")
    print("The text can be relevant and still blocked because of its source.")
    show_policy(["promo"])
    show_policy(["promo", "autogen"])
    show_policy([])
    print("\nReflection: which changes are relevance changes, and which are admissibility changes?")


if __name__ == "__main__":
    main()

