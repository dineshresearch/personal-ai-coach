"""P3 acceptance: corpus integrity, index build, hybrid ranking quality, citation packaging."""
from __future__ import annotations

import re
import time
from collections import Counter
from datetime import date, datetime, time as dtime, timedelta
from pathlib import Path

import pytest
import yaml

from coach.retrieve import (
    Card,
    build_index,
    build_queries,
    dense,
    ensure_index,
    index_ready,
    lexical,
    load_cards,
    precedents,
    render_pack,
    retrieve_for,
    rrf,
    search,
    search_many,
)
from coach.retrieve.encoder import DIM, STOP, cosine, encode, grams, normalize
from coach.schema.plan import DayPlan, Decision, NutritionTarget, RecoveryProtocol, TrainingBlock
from coach.store.db import Database

QUERIES = Path(__file__).resolve().parents[1] / "data" / "corpus" / "queries.yaml"


@pytest.fixture(scope="module")
def corpus():
    return load_cards()


@pytest.fixture(scope="module")
def idx(corpus):
    db = Database(":memory:")
    build_index(db, corpus)
    return db


def plan_for(day: date, intent: str = "aerobic", excerpt: str = "") -> DayPlan:
    training = None
    if intent != "rest":
        training = TrainingBlock(type="zone2", duration_min=50, zone="z2")
    return DayPlan(
        date=day, intent=intent, training=training,
        nutrition=NutritionTarget(kcal=2200, protein_g=110, carb_g=260, fat_g=70),
        recovery=RecoveryProtocol(sleep_target_min=470),
        rationale=(excerpt + " " if excerpt else "")
        + "the day stayed inside its budget with nothing else worth calling out",
        confidence=0.6, citations=[],
    )


def decision_for(day: date, intent: str = "aerobic", excerpt: str = "") -> Decision:
    return Decision(
        date=day, plan=plan_for(day, intent, excerpt), trace_id=f"tr-{day.isoformat()}",
        created_at=datetime.combine(day, dtime(7, 0)), model="simulated-coach-v1",
    )


# ------------------------------------------------------------------ corpus integrity
def test_corpus_meets_size_floor(corpus):
    assert len(corpus) >= 60


def test_card_ids_unique(corpus):
    ids = [c.id for c in corpus]
    assert len(ids) == len(set(ids))


def test_modalities_are_balanced_enough_to_cite(corpus):
    from coach.retrieve.cards import MODALITIES

    counts = Counter(c.modality for c in corpus)
    assert set(counts) <= set(MODALITIES)
    for modality in ("training", "nutrition", "recovery"):
        assert counts[modality] >= 12, f"{modality} has only {counts[modality]} cards"


def test_every_card_is_citable(corpus):
    """A card with no `when` cannot justify a decision, and no `never` cannot refuse one."""
    assert all(c.body.strip().count(" ") > 25 for c in corpus)
    assert all(c.when and c.never for c in corpus)
    assert all(len(c.title) < 70 for c in corpus)


def test_duplicate_card_ids_rejected(tmp_path, corpus):
    text = yaml.safe_dump({"cards": [corpus[0].model_dump(), corpus[0].model_dump()]})
    path = tmp_path / "dupes.yaml"
    path.write_text(text, encoding="utf-8")
    with pytest.raises(ValueError, match="duplicate card ids"):
        load_cards(path)


def test_yaml_numbers_coerced_to_tag_strings(corpus):
    acwr = next(c for c in corpus if c.id == "tr-acwr-band")
    assert acwr.tags["threshold"] == "1.5"


def test_no_verbatim_guideline_text(corpus):
    """Cards are paraphrased heuristics; the corpus must not become a quotation store."""
    banned = ["according to the ACSM position stand", "as published in", "et al.", "Copyright"]
    assert all(b.lower() not in c.body.lower() for c in corpus for b in banned)


# ------------------------------------------------------------------ index build
def test_index_builds_fast(corpus):
    db = Database(":memory:")
    started = time.perf_counter()
    stats = build_index(db, corpus)
    elapsed = time.perf_counter() - started
    assert stats["cards"] == len(corpus)
    assert stats["dim"] == DIM
    assert elapsed < 60.0, "index build budget is 60s"


def test_fts_and_vectors_agree_with_cards(idx, corpus):
    assert idx.conn.execute("SELECT COUNT(*) FROM cards").fetchone()[0] == len(corpus)
    assert idx.conn.execute("SELECT COUNT(*) FROM cards_fts").fetchone()[0] == len(corpus)
    assert set(idx.all_vectors()) == {c.id for c in corpus}


def test_ensure_index_is_idempotent(corpus):
    db = Database(":memory:")
    assert not index_ready(db)
    first = ensure_index(db)
    assert first["rebuilt"] is True
    second = ensure_index(db)
    assert second["rebuilt"] is False
    assert db.conn.execute("SELECT COUNT(*) FROM vectors").fetchone()[0] == len(corpus)


def test_search_refuses_to_retrieve_nothing_from_an_unindexed_store():
    """`coach ingest` without `--index` used to make the full arm plan with zero evidence."""
    db = Database(":memory:")
    assert not index_ready(db)
    hits = search(db, "hrv dip threshold week", top_k=5)
    assert hits, "an unindexed store must index itself rather than return nothing"
    assert index_ready(db)


# ------------------------------------------------------------------ encoder
def test_encoder_is_deterministic():
    assert encode("sleep debt repayment bedtime") == encode("sleep debt repayment bedtime")


def test_encoder_ignores_case_and_punctuation():
    assert encode("HRV dip!") == encode("  hrv   dip ")


def test_normalise_stops_and_grams_weighted():
    assert normalize("It's a 2.5 SD dip.") == "it s a 2 5 sd dip"
    terms = grams("protein intake per kilogram")
    assert ("protein", 1.0) in terms
    assert all(w in (1.0, 0.8, 0.4) for _t, w in terms)


def test_cosine_bounds_and_zero_vector():
    a = encode("long slow distance aerobic")
    assert -1.0 <= cosine(a, a) <= 1.0
    assert cosine(a, a) == pytest.approx(1.0, abs=1e-9)
    assert cosine([0.0] * DIM, a) == 0.0
    assert cosine(a, [0.1] * 8) == 0.0


def test_semantic_proximity_direction():
    near = cosine(encode("week to week load step up"), encode("progressive weekly load increase"))
    far = cosine(encode("week to week load step up"), encode("beetroot juice race morning"))
    assert near > far


# ------------------------------------------------------------------ fusion math
def test_rrf_rewards_agreement():
    scores, ranks = rrf([("lexical", [("a", 9.0), ("b", 8.0)], 1.0),
                         ("dense", [("b", 0.5), ("c", 0.4)], 1.0)])
    assert scores["b"] > scores["a"]
    assert scores["b"] > scores["c"]
    assert ranks["a"] == {"lexical": 1}


def test_rrf_weight_scales_contribution():
    unweighted, _ = rrf([("lexical", [("a", 1.0)], 1.0), ("dense", [("b", 1.0)], 1.0)])
    damped, _ = rrf([("lexical", [("a", 1.0)], 1.0), ("dense", [("b", 1.0)], 0.3)])
    assert damped["a"] > damped["b"]
    assert unweighted["a"] == pytest.approx(unweighted["b"], rel=1e-9)


def test_low_confidence_dense_channel_is_damped(idx):
    """Noise from the hashed encoder must not veto a clean BM25 hit."""
    hits = search(idx, "the tendon below my kneecap is stiff every morning", top_k=6)
    assert "sa-tendinopathy" in [h.card_id for h in hits]


def test_dense_floor_drops_unrelated_cards(idx):
    vectors = idx.all_vectors()
    scored = dense(idx, "electrolytes sodium sweat rate hydration", vectors, limit=40)
    assert all(s > 0.12 for _cid, s in scored)
    assert len(scored) < len(vectors)


# ------------------------------------------------------------------ acceptance metrics
def test_recall_and_mrr_clear_the_gate(idx):
    labelled = yaml.safe_load(QUERIES.read_text(encoding="utf-8"))["queries"]
    assert len(labelled) >= 30
    vectors = idx.all_vectors()
    hits = 0
    reciprocal = []
    for item in labelled:
        ranked = [h.card_id for h in search(idx, item["query"], top_k=6, vectors=vectors)]
        wanted = set(item["expect"])
        if wanted & set(ranked):
            hits += 1
            reciprocal.append(1.0 / (1 + ranked.index(next(c for c in ranked if c in wanted))))
        else:
            reciprocal.append(0.0)
    recall = hits / len(labelled)
    mrr = sum(reciprocal) / len(labelled)
    assert recall >= 0.90, f"recall@6 {recall:.3f}"
    assert mrr >= 0.70, f"MRR {mrr:.3f}"


def test_labels_reference_real_cards():
    labelled = yaml.safe_load(QUERIES.read_text(encoding="utf-8"))["queries"]
    ids = {c.id for c in load_cards()}
    for item in labelled:
        assert item["primary"] in ids
        assert set(item["expect"]) <= ids
        assert item["primary"] in item["expect"]


def test_retrieval_is_stable_across_rebuilds(corpus):
    a, b = Database(":memory:"), Database(":memory:")
    build_index(a, corpus)
    build_index(b, list(reversed(corpus)))
    q = "how many grams of carbohydrate per hour during a long ride"
    assert [h.card_id for h in search(a, q, 6)] == [h.card_id for h in search(b, q, 6)]


# ------------------------------------------------------------------ filters and hygiene
def test_modality_filter_never_widens(idx):
    unfiltered = {h.card_id for h in search(idx, "protein target per kilogram", top_k=20)}
    filtered = {h.card_id: h.modality for h in
                search(idx, "protein target per kilogram", top_k=20, modality="nutrition")}
    assert set(filtered) <= unfiltered
    assert set(filtered.values()) == {"nutrition"}


def test_exclude_is_honoured(idx):
    hits = search(idx, "sleep debt", top_k=5, exclude={"rc-sleep-debt-repay", "rc-sleep-first"})
    assert "rc-sight-debt-repay" not in [h.card_id for h in hits]
    assert "rc-sleep-debt-repay" not in [h.card_id for h in hits]


def test_fts_operators_cannot_break_the_query(idx):
    """Context text reaches the retriever; FTS syntax must be inert."""
    for hostile in ['tendon AND OR NOT', 'tendon*", "body', 'NEAR/4 protein', 'sleep (', 'a*']:
        assert isinstance(lexical(idx, hostile), list)
        assert isinstance(search(idx, hostile, top_k=3), list)


def test_empty_and_whitespace_queries(idx):
    assert search(idx, "", top_k=5) == []
    assert search(idx, "   ", top_k=5) == []
    assert lexical(idx, "the is a of") == []


def test_search_many_keeps_each_facet_champion(idx):
    """Cross-facet fusion must not bury the best hit of an individual facet."""
    one = search(idx, "sleep debt", top_k=3)
    many = search_many(idx, ["sleep debt", "resting heart rate elevated"], top_k=8)
    assert len(many) == 8
    assert len({h.card_id for h in many}) == 8
    assert one[0].card_id in {h.card_id for h in many}
    assert "rc-rhr-trend" in {h.card_id for h in many}


def test_search_many_prefers_cards_relevant_to_several_facets(idx):
    single = search_many(idx, ["sleep debt"], top_k=8)
    dual = search_many(idx, ["sleep debt", "bedtime and sleep quality"], top_k=8)
    top_single = [h.card_id for h in single][:4]
    top_dual = [h.card_id for h in dual][:4]
    assert set(top_single) & set(top_dual), "sleep cards must survive the second facet"


def test_hits_carry_citation_payload(idx):
    hit = search(idx, "how much protein per day while dieting", top_k=1)[0]
    assert hit.title and len(hit.body) > 60
    assert hit.lexical_rank is not None
    assert hit.score > 0


# ------------------------------------------------------------------ facet queries
def test_facet_queries_follow_the_limiter(ctx):
    facets = build_queries(ctx)
    assert facets
    if ctx.signals.limiter == "sleep":
        assert any("sleep debt" in f for f in facets)
    elif ctx.signals.limiter == "autonomic":
        assert any("HRV dip" in f or "resting heart rate" in f for f in facets)


def test_facet_queries_are_deduplicated(ctx):
    facets = build_queries(ctx)
    assert len(facets) == len({f.lower() for f in facets})


def test_injury_text_reaches_the_retriever(ctx):
    if not ctx.profile.injuries:
        pytest.skip("persona without injury history")
    facets = build_queries(ctx)
    assert any("tendon" in f for f in facets)


def test_race_window_adds_taper_facet(ctx):
    with_race = ctx.model_copy(update={"days_to_race": 9})
    assert any("taper" in f for f in build_queries(with_race, None))
    assert not any("taper" in f for f in build_queries(ctx.model_copy(update={"days_to_race": None}), None))


def test_appraisal_reasons_are_used_as_facets(ctx):
    from coach.schema.context import Appraisal
    app = Appraisal(limiter="sleep", headline="sleep is the limiter today",
                    reasons=["debt is 240 minutes", "bedtime drifted later"],
                    recommended_intent="rest")
    facets = build_queries(ctx, app)
    assert facets[0] == "sleep is the limiter today"
    assert any("rest day" in f for f in facets)


# ------------------------------------------------------------------ precedents
def test_precedents_empty_without_history(ctx):
    db = Database(":memory:")
    assert precedents(db, ctx) == []


def test_precedents_prefers_similar_state_over_recency(ctx):
    """The sleep-limited day must come back for a sleep-limited athlete, not the newest day."""
    sleeping = ctx.model_copy(update={
        "signals": ctx.signals.model_copy(update={"limiter": "sleep"})})
    db = Database(":memory:")
    far = sleeping.date - timedelta(days=20)
    near = sleeping.date - timedelta(days=1)
    db.save_decision(decision_for(far, "rest", "sleep debt dominates, sleep is the limiter"))
    db.save_decision(decision_for(near, "aerobic", "routine easy aerobic day, nothing limiting"))
    got = precedents(db, sleeping, n=2)
    assert got[0].date == far, "state similarity must outrank recency"
    assert got[1].date == near


def test_precedents_window_excludes_the_future(ctx):
    db = Database(":memory:")
    db.save_decision(decision_for(ctx.date + timedelta(days=2), "aerobic"))
    assert precedents(db, ctx) == []


# ------------------------------------------------------------------ pack + prompt block
def test_retrieve_for_returns_citable_pack(idx, ctx):
    pack = retrieve_for(idx, ctx, top_k=6)
    assert pack.query
    assert len(pack.cards) == 6
    assert len({c.card_id for c in pack.cards}) == 6
    assert all(c.card_id in {x.id for x in load_cards()} for c in pack.cards)


def test_render_pack_numbers_cards_and_separates_precedents(idx, ctx):
    db = Database(":memory:")
    build_index(db, load_cards())
    db.save_decision(decision_for(ctx.date - timedelta(days=3), "aerobic", "easy day"))
    pack = retrieve_for(db, ctx, top_k=4)
    text = render_pack(pack)
    numbered = [ln for ln in text.splitlines() if re.match(r"^\d+\. \[[a-z]{2}-", ln)]
    assert len(numbered) == 4
    assert text.startswith("1. [")
    assert "Apply when:" in text and "Do not apply when:" in text
    assert "Your recent decisions for this athlete:" in text
    assert "(no guideline cards retrieved)" not in text


def test_render_pack_handles_empty_retrieval(ctx):
    from coach.schema.context import RetrievalPack
    empty = RetrievalPack(query="nothing matching")
    assert render_pack(empty) == "(no guideline cards retrieved)"


def test_render_pack_truncates_to_prompt_budget(idx, ctx):
    pack = retrieve_for(idx, ctx, top_k=8)

    def numbered(text: str) -> int:
        return len([ln for ln in text.splitlines() if re.match(r"^\d+\. \[", ln)])

    three, eight = render_pack(pack, max_cards=3), render_pack(pack, max_cards=8)
    assert numbered(three) == 3
    assert numbered(eight) == 8
    assert len(three) < len(eight)


def test_render_pack_falls_back_for_unknown_card_id(ctx):
    """A decision citing a card that has since left the corpus must still render."""
    from coach.schema.context import Hit, RetrievalPack

    pack = RetrievalPack(query="q", cards=[Hit(card_id="tr-gone", score=0.1, title="Retired rule",
                                               body="x", modality="training")])
    assert "tr-gone" in render_pack(pack)
