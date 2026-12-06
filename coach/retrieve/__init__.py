"""Retrieval layer: guideline cards (BM25 + hashed dense, RRF fused) and personal precedents."""
from __future__ import annotations

from .cards import CORPUS, Card, cards_by_id, load_cards
from .hybrid import (
    build_queries,
    dense,
    index_quality,
    lexical,
    precedents,
    render_pack,
    retrieve_for,
    rrf,
    search,
    search_many,
)
from .index import build_index, ensure_index, index_ready

__all__ = [
    "CORPUS", "Card", "cards_by_id", "load_cards",
    "build_index", "ensure_index", "index_ready",
    "build_queries", "dense", "index_quality", "lexical", "precedents", "render_pack",
    "retrieve_for", "rrf", "search", "search_many",
]
