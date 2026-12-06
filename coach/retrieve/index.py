"""Index build: cards into FTS5 (porter BM25) plus hashed-n-gram dense vectors."""
from __future__ import annotations

import time

from ..store.db import Database
from .cards import Card, load_cards
from .encoder import DIM, encode, sentence_model

INDEX_KIND = "cards"


def build_index(db: Database, cards: list[Card] | None = None,
                use_transformer: bool = False) -> dict:
    """Store cards, their BM25 rows and dense vectors. Returns build stats."""
    started = time.perf_counter()
    cards = cards if cards is not None else load_cards()
    n = db.replace_cards(cards)

    model = sentence_model() if use_transformer else None
    vectors = []
    for c in cards:
        text = f"{c.title}. {c.index_text()}"
        if model is not None:  # pragma: no cover - optional path
            vectors.append((c.id, [float(x) for x in model.encode(text).tolist()]))
        else:
            vectors.append((c.id, encode(text)))
    db.put_vectors(vectors)

    db.meta_set("index_cards", str(n))
    db.meta_set("index_dim", str(len(vectors[0][1]) if vectors else 0))
    db.meta_set("index_encoder", "transformer" if model is not None else "hashed-ngram")
    db.meta_set("index_built_at", time.strftime("%Y-%m-%dT%H:%M:%S"))
    return {
        "cards": n,
        "dim": len(vectors[0][1]) if vectors else 0,
        "encoder": "transformer" if model is not None else "hashed-ngram",
        "seconds": round(time.perf_counter() - started, 2),
    }


def index_ready(db: Database) -> bool:
    return db.meta_get("index_cards") is not None and db.conn.execute(
        "SELECT COUNT(*) FROM vectors").fetchone()[0] > 0


def ensure_index(db: Database) -> dict:
    if index_ready(db):
        return {"cards": int(db.meta_get("index_cards", "0")), "rebuilt": False}
    stats = build_index(db)
    stats["rebuilt"] = True
    return stats
