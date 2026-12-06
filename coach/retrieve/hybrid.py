"""Hybrid retrieval: BM25 + dense fused by reciprocal-rank fusion, with faceted queries.

The context is turned into several small queries instead of one long one, because a single
sentence mixing "HRV", "deadline" and "protein" retrieves nothing well. Fusion over facets also
gives the wanted behaviour for free: a card that shows up in more than one facet rises.
"""
from __future__ import annotations

import sqlite3
from typing import Iterable, Optional

import yaml

from ..paths import DATA_ROOT
from ..schema.context import Appraisal, DayContext, Hit, RetrievalPack
from ..store.db import Database
from .cards import Card, load_cards
from .encoder import STOP, cosine, encode
from .index import ensure_index

RRF_K = 60.0
# bm25() needs one weight per FTS column, in order, including the unused id column.
COLUMN_WEIGHTS = (0.0, 4.0, 1.5, 2.5, 1.2, 2.0)  # id, title, body, when, never, tags
DENSE_CANDIDATES = 20
FACET_CANDIDATES = 12  # candidates each facet contributes to the cross-facet fusion
# Measured on this corpus: real matches land near 0.22 cosine, unrelated cards cluster under
# 0.15. Below the confident line the dense channel is noise, and equal-weight fusion lets noise
# veto a correct BM25 hit.
DENSE_FLOOR = 0.12
DENSE_CONFIDENT = 0.19
LOW_CONFIDENCE_WEIGHT = 0.3


def _quote(text: str) -> str:
    """FTS5 syntax is an injection surface if context text is passed raw. OR of quoted terms."""
    words = [w for w in text.lower().replace("/", " ").split() if w and w not in STOP]
    return " OR ".join(f'"{w}"' for w in dict.fromkeys(words)) or ""


def lexical(db: Database, query: str, limit: int = 40) -> list[tuple[str, float]]:
    q = _quote(query)
    if not q:
        return []
    try:
        return db.fts_search(q, limit=limit, weights=COLUMN_WEIGHTS)
    except sqlite3.OperationalError:
        # Only malformed MATCH syntax belongs here. A broad except would swallow a broken
        # query and report "nothing relevant", which is worse than crashing.
        return []


def dense(db: Database, query: str, vectors: dict[str, list[float]],
          limit: int = DENSE_CANDIDATES) -> list[tuple[str, float]]:
    if not query.strip() or not vectors:
        return []
    qv = encode(query)
    scored = [(cid, cosine(qv, vec)) for cid, vec in vectors.items()]
    scored.sort(key=lambda x: (-x[1], x[0]))
    return [(cid, s) for cid, s in scored[:limit] if s > DENSE_FLOOR]


def _hydrate(db: Database, scores: dict[str, float], ranks: dict[str, dict[str, int]],
             top_k: int, exclude: set[str], modality: Optional[str]) -> list[Hit]:
    rows = {r["id"]: dict(r) for r in db.all_cards()}
    ordered = sorted(scores.items(), key=lambda x: (-x[1], x[0]))
    hits: list[Hit] = []
    for cid, score in ordered:
        if cid in exclude or cid not in rows:
            continue
        row = rows[cid]
        if modality and row["modality"] != modality:
            continue
        r = ranks.get(cid, {})
        hits.append(Hit(
            card_id=cid, score=round(score, 5), title=row["title"], body=row["body"],
            modality=row["modality"],
            lexical_rank=r.get("lexical") or r.get("lexical0"),
            dense_rank=r.get("dense") or r.get("dense0"),
        ))
        if len(hits) >= top_k:
            break
    return hits


def rrf(rankings: Iterable[tuple[str, list[tuple[str, float]], float]],
        k: float = RRF_K) -> tuple[dict[str, float], dict[str, dict[str, int]]]:
    """Fuse weighted ranked lists. Score is agreement between retrievers, not their magnitudes."""
    scores: dict[str, float] = {}
    ranks: dict[str, dict[str, int]] = {}
    for name, ranked, weight in rankings:
        for position, (cid, _score) in enumerate(ranked, start=1):
            scores[cid] = scores.get(cid, 0.0) + weight / (k + position)
            ranks.setdefault(cid, {})[name] = position
    return scores, ranks


def _channels(db: Database, query: str,
              vectors: dict[str, list[float]]) -> list[tuple[str, list[tuple[str, float]], float]]:
    """BM25 always counts; the hashed encoder only counts when it is actually confident."""
    lex = lexical(db, query)
    den = dense(db, query, vectors)
    strength = den[0][1] if den else 0.0
    weight = 1.0 if strength >= DENSE_CONFIDENT else LOW_CONFIDENCE_WEIGHT
    return [("lexical", lex, 1.0), ("dense", den, weight)]


def _fused(db: Database, query: str, vectors: dict[str, list[float]],
           limit: int = FACET_CANDIDATES) -> tuple[list[tuple[str, float]], dict[str, dict[str, int]]]:
    """One query, both channels, fused. Returns ranked (id, score) plus per-channel best rank."""
    channels = _channels(db, query, vectors)
    scores, ranks = rrf(channels)
    ordered = sorted(scores.items(), key=lambda x: (-x[1], x[0]))[:limit]
    best: dict[str, dict[str, int]] = {}
    for name, ranked, _w in channels:
        for position, (cid, _s) in enumerate(ranked, start=1):
            slot = "lexical" if name == "lexical" else "dense"
            if cid not in best:
                best[cid] = {}
            best[cid][slot] = min(best[cid].get(slot, position), position)
    return ordered, best


def _vectors_for(db: Database, vectors: Optional[dict[str, list[float]]]) -> dict[str, list[float]]:
    """Dense vectors for the store, indexing first if it was ingested without `--index`.

    An unindexed store returns no hits at all, which on the full arm would look like a coach that
    decided not to cite anything rather than a retrieval step that had nothing to search.
    """
    vecs = vectors if vectors is not None else db.all_vectors()
    if not vecs:
        ensure_index(db)
        vecs = db.all_vectors()
    return vecs


def search(db: Database, query: str, top_k: int = 6, modality: Optional[str] = None,
           exclude: Iterable[str] = (),
           vectors: Optional[dict[str, list[float]]] = None) -> list[Hit]:
    """Single-query hybrid search — this is the entry point the labelled recall test uses."""
    vecs = _vectors_for(db, vectors)
    ordered, best = _fused(db, query, vecs, limit=40)
    return _hydrate(db, dict(ordered), best, top_k, set(exclude), modality)


def search_many(db: Database, queries: list[str], top_k: int = 8,
                modality: Optional[str] = None, exclude: Iterable[str] = (),
                vectors: Optional[dict[str, list[float]]] = None) -> list[Hit]:
    """Two-level fusion: channels fuse inside a facet, facets fuse across the pack.

    Flat fusion over every facet's two lists let a card that was merely mediocre in four lists
    beat a card that was first in one. Facet-level fusion keeps each facet's champion.
    """
    vecs = _vectors_for(db, vectors)
    rankings: list[tuple[str, list[tuple[str, float]], float]] = []
    best: dict[str, dict[str, int]] = {}
    for i, q in enumerate(queries):
        ordered, per = _fused(db, q, vecs)
        rankings.append((f"facet{i}", ordered, 1.0))
        for cid, slots in per.items():
            for slot, position in slots.items():
                merged = best.setdefault(cid, {})
                merged[slot] = min(merged.get(slot, position), position)
    scores, _ = rrf(rankings)
    return _hydrate(db, scores, best, top_k, set(exclude), modality)


def build_queries(ctx: DayContext, appraisal: Optional[Appraisal] = None,
                  modalities: Optional[list[str]] = None) -> list[str]:
    """Controlled-vocabulary facet queries: the phrasing is ours, so it matches the corpus."""
    s, l, c, n = ctx.signals, ctx.load, ctx.calendar, ctx.nutrition_state
    facets: list[str] = []

    if appraisal is not None:
        if appraisal.headline:
            facets.append(appraisal.headline)
        facets.extend(appraisal.reasons[:4])
        if appraisal.recommended_intent in ("hiit", "threshold", "quality"):
            facets.append("interval session intensity distribution hard day structure spacing")
        if appraisal.recommended_intent == "rest":
            facets.append("rest day recovery sleep light activity no structured session symptoms")

    if s.limiter == "sleep" or s.sleep_debt_min > 120:
        facets.append("sleep debt repayment bedtime consistency how much sleep do I need")
    if s.limiter == "autonomic" or s.hrv_delta_sd <= -1.5 or s.rhr_delta_bpm >= 6:
        facets.append("HRV dip below baseline resting heart rate elevated hard day contraindicated")
    if s.limiter == "life_stress" or c.life_load_score >= 55 or c.travel:
        facets.append("life stress workload calendar travel time zone load budget reduce intensity")
    if l.acwr > 1.3 or abs(l.weekly_delta_pct) > 12:
        facets.append("acute chronic workload ratio week to week load step up percentage injury risk")
    if l.quality_days_last_7 >= 2 or l.rest_days_this_week == 0:
        facets.append("rest day minimum spacing between quality sessions polarised distribution")
    if c.max_session_min < 50 or c.late_finish is not None:
        facets.append("short time available evening session time efficient training maintenance mode")
    if n.protein_per_kg and n.protein_per_kg < 1.5:
        facets.append("protein target grams per kilogram distribution meals lean mass deficit")
    if n.balance_kcal < -350 or ctx.profile.goal == "fat_loss":
        facets.append("energy deficit size safe rate low energy availability performance plateau")
    if appraisal is None and n.carb_availability == "low":
        facets.append("carbohydrate before a session pre-session fuelling glycogen race fuelling")
    if ctx.days_to_race is not None and ctx.days_to_race <= 21:
        facets.append("race week taper reduce volume keep intensity freshness")
    if s.symptoms:
        facets.append("symptoms illness neck check red flags when to stop training refer to a doctor")
    if ctx.profile.injuries:
        facets.append(" ".join(ctx.profile.injuries) + " tendon load knee hills modify pain")

    if not facets:
        facets.append("training plan weekly structure rest days recovery sleep nutrition basics")
    if modalities:
        facets.append(" ".join(modalities))

    out: list[str] = []
    seen: set[str] = set()
    for f in facets:
        f = " ".join((f or "").split()).strip()
        if f and f.lower() not in seen:
            seen.add(f.lower())
            out.append(f)
    return out


def retrieve_for(db: Database, ctx: DayContext, appraisal: Optional[Appraisal] = None,
                 top_k: int = 8, exclude: Iterable[str] = (),
                 vectors: Optional[dict[str, list[float]]] = None) -> RetrievalPack:
    """Cards plus personal precedents for one decision. This informs the model; it decides nothing."""
    queries = build_queries(ctx, appraisal)
    cards = search_many(db, queries, top_k=top_k, exclude=exclude, vectors=vectors)
    return RetrievalPack(query=" | ".join(queries), cards=cards,
                         precedents=precedents(db, ctx, n=6))


def precedents(db: Database, ctx: DayContext, n: int = 6) -> list:
    """Recent own decisions, ranked by state similarity, so the model sees precedent not proof."""
    summaries = db.recent_summaries(ctx.date, n=max(30, n * 4))
    if not summaries:
        return []
    high_acwr = ctx.load.acwr > 1.3
    travelling = ctx.calendar.travel
    limiter = ctx.signals.limiter

    def similarity(s) -> float:
        score = 1.0 / (1.0 + max(0, (ctx.date - s.date).days))
        text = (s.rationale_excerpt or "").lower()
        if high_acwr and ("acwr" in text or "load" in text):
            score += 0.4
        if travelling and "travel" in text:
            score += 0.3
        if limiter != "none" and limiter in text:
            score += 0.5
        if s.intent == "rest" and limiter != "none":
            score += 0.2
        return score

    ranked = sorted(summaries, key=lambda s: (-similarity(s), -s.date.toordinal()))
    return ranked[:n]


def render_pack(pack: RetrievalPack, cards: Optional[list[Card]] = None,
                max_cards: int = 6) -> str:
    """Prompt block: numbered so the model cites by id, with precedents kept visually separate."""
    by_id = {c.id: c for c in (cards if cards is not None else load_cards())}
    lines = []
    for i, hit in enumerate(pack.cards[:max_cards], start=1):
        card = by_id.get(hit.card_id)
        lines.append(f"{i}. " + (card.render() if card else f"[{hit.card_id}] {hit.title}"))
    if not lines:
        lines.append("(no guideline cards retrieved)")
    if pack.precedents:
        lines.append("")
        lines.append("Your recent decisions for this athlete:")
        for p in pack.precedents[:4]:
            lines.append(
                f"- {p.date.isoformat()} {p.intent} {p.session} {p.duration_min}min "
                f"{(p.rationale_excerpt or '')[:90]}"
            )
    return "\n".join(lines)


LABELLED_QUERIES = DATA_ROOT / "corpus" / "queries.yaml"


def index_quality(db: Database, k: int = 6) -> tuple[float, float, int]:
    """recall@k and MRR against the labelled query set.

    This is the check that keeps the BM25 + hashed-n-gram substitution honest: a transformer
    embedder was not affordable here, so the retrieval gate is measured rather than trusted.
    """
    labelled = yaml.safe_load(LABELLED_QUERIES.read_text(encoding="utf-8"))["queries"]
    vectors = db.all_vectors()
    hits, reciprocal = 0, []
    for item in labelled:
        ranked = [h.card_id for h in search(db, item["query"], top_k=k, vectors=vectors)]
        wanted = [c for c in ranked if c in set(item["expect"])]
        if wanted:
            hits += 1
            reciprocal.append(1.0 / (1 + ranked.index(wanted[0])))
        else:
            reciprocal.append(0.0)
    n = len(labelled)
    return hits / n, sum(reciprocal) / n, n
