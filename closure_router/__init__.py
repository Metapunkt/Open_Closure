"""closure_router — Open Closure Router, role-masked attention over a trusted closure.

The decision component of Open Closure: given an external mask of which inputs are FORBIDDEN, it
provably ignores them (audited leakage == 0) and is therefore robust to misleading shortcuts hidden
in that channel. Not a novel mechanism; a guarantee + a framing.
"""

from .core import ClosureExample, ClosureRouter, OpenClosureRouter, FullAttentionBaseline
from .encoder import TextEncoder
from .datasets import make_closure_dataset
from .closure import (
    Schema,
    FieldSpec,
    SchemaClosureBuilder,
    TextClosureBuilder,
    keyword_role_classifier,
    Item,
    ClosureItem,
    AdmissibilityRule,
    ProvenanceRule,
    KeywordPolicyRule,
    PredicateRule,
    RelevanceScorer,
    ClosureConstructor,
    ALLOWED,
    FORBIDDEN,
    SELECTED,
    COMPLEMENT,
    LATENT,
    BLOCKED,
)

__all__ = [
    "ClosureExample",
    "ClosureRouter",
    "OpenClosureRouter",
    "FullAttentionBaseline",
    "TextEncoder",
    "make_closure_dataset",
    "Schema",
    "FieldSpec",
    "SchemaClosureBuilder",
    "TextClosureBuilder",
    "keyword_role_classifier",
    "Item",
    "ClosureItem",
    "AdmissibilityRule",
    "ProvenanceRule",
    "KeywordPolicyRule",
    "PredicateRule",
    "RelevanceScorer",
    "ClosureConstructor",
    "ALLOWED",
    "FORBIDDEN",
    "SELECTED",
    "COMPLEMENT",
    "LATENT",
    "BLOCKED",
]
