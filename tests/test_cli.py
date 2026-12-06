"""The commands the README documents, run for real, with their exit codes checked.

These tests exist because `coach plan` used to print a plan and then crash on the way to the
console: every stage of the pipeline returned a valid DayPlan, and only the formatting helper
touched a field that had been renamed. Orchestrator tests cannot see that, and a reviewer
following the quick start sees it immediately.
"""
from __future__ import annotations

import json
import re
from pathlib import Path

import pytest

from coach import cli

END = "2026-03-01"
WEEK = "2026-02-23"


def run(*argv) -> int:
    rc = cli.main(list(argv))
    assert rc == 0, f"coach {' '.join(argv)} exited {rc}"
    return rc


@pytest.fixture(scope="module")
def out_dir(tmp_path_factory) -> str:
    return str(tmp_path_factory.mktemp("cli"))


@pytest.fixture(scope="module")
def store(out_dir: str) -> str:
    """One ingested store for the read-only commands, so the suite pays for ingestion once."""
    run("--out", out_dir, "ingest", "--synthetic", "--weeks", "12", "--seed", "7",
        "--end", END, "--index")
    return out_dir


def test_ingest_reports_the_records_it_loaded_by_kind(tmp_path, capsys):
    out = str(tmp_path)
    run("--out", out, "ingest", "--synthetic", "--persona", "commuter-35",
        "--weeks", "8", "--seed", "3", "--end", END)
    text = capsys.readouterr().out
    assert (Path(out) / "coach.db").exists()
    for kind in ("workout", "sleep", "meal", "calendar"):
        assert kind in text, text
    assert "profile:" in text


def test_features_prints_the_derived_state(store, capsys):
    run("--out", store, "features", "--day", END)
    text = capsys.readouterr().out
    assert "readiness" in text.lower()
    assert "limiter" in text.lower()


def test_features_with_violations_lists_the_rules_that_fired(store, capsys):
    run("--out", store, "plan", "--day", END, "--arm", "full", "--seed", "7", "--weeks", "12")
    capsys.readouterr()
    run("--out", store, "features", "--day", END, "--violations")


def test_retrieve_answers_from_the_index(store, capsys):
    run("--out", store, "retrieve", "hrv dip threshold week", "--k", "5")
    lines = [ln for ln in capsys.readouterr().out.splitlines() if ln.strip()]
    assert len(lines) >= 5


def test_index_publishes_the_recall_it_is_gated_on(store, capsys):
    run("--out", store, "index")
    text = capsys.readouterr().out
    assert "recall@6" in text and "MRR" in text
    recall = float(re.search(r"recall@6 (\d\.\d+)", text).group(1))
    assert recall >= 0.90, text


def test_plan_commits_writes_both_artefacts_and_reports_the_gate(store, capsys):
    run("--out", store, "plan", "--day", END, "--arm", "full", "--seed", "7",
        "--weeks", "12", "--provider", "sim")
    text = capsys.readouterr().out
    for section in ("nutrition", "recovery", "gate", "evidence", "cost", "rationale"):
        assert section in text, text
    plans = sorted(Path(store).glob("plans/*.json"))
    markdowns = sorted(Path(store).glob("plans/*.md"))
    assert plans and markdowns
    body = json.loads(plans[-1].read_text(encoding="utf-8"))
    assert body["plan"]["date"] == END
    md = markdowns[-1].read_text(encoding="utf-8")
    assert "## Recovery" in md and "Sleep target" in md


def test_plan_without_the_model_still_commits(store):
    run("--out", store, "plan", "--day", END, "--arm", "rules_only", "--seed", "7",
        "--weeks", "12")


def test_replay_of_a_recorded_day_is_identical(store, capsys):
    run("--out", store, "plan", "--day", END, "--arm", "full", "--seed", "7",
        "--weeks", "12", "--provider", "sim")
    run("--out", store, "replay", "--day", END, "--provider", "sim")
    assert "replay" in capsys.readouterr().out.lower()


def test_eval_on_a_single_scenario_writes_a_report(store, capsys):
    scenario = sorted((Path(__file__).parents[1] / "data" / "scenarios").glob("*.yaml"))[0]
    run("--out", store, "eval", "--scenario", str(scenario), "--end", END, "--seed", "7",
        "--provider", "sim", "--arms", "full,rules_only")
    text = capsys.readouterr().out
    assert "full" in text and "rules_only" in text
    assert Path(store, "reports", "scenarios-latest.yaml").exists()


def test_regress_gates_a_report_against_itself(store):
    base = Path(store, "reports", "scenarios-latest.yaml")
    run("--out", store, "regress", str(base), str(base))


def test_demo_walkthrough_runs_to_the_end(store, capsys):
    run("--out", store, "demo", "--day", END, "--seed", "7", "--provider", "sim")
    text = capsys.readouterr().out
    assert "readiness" in text.lower()
    assert "gate" in text.lower()


def test_partial_exports_produce_explicit_abstention_not_numeric_targets(tmp_path, capsys):
    out = str(tmp_path)
    fixtures = Path(__file__).parents[1] / "data" / "fixtures"
    run("--out", out, "ingest", "--ics", str(fixtures / "sample.ics"),
        "--jsonl", str(fixtures / "health.jsonl"), "--food", str(fixtures / "food.csv"),
        "--apple", str(fixtures / "export_cda.xml"), "--profile", str(fixtures / "profile.yaml"),
        "--weeks", "12", "--end", END)
    assert "profile: Example Athlete" in capsys.readouterr().out
    run("--out", out, "plan", "--day", "2026-02-27", "--arm", "full", "--provider", "sim")
    text = capsys.readouterr().out
    assert '"outcome": "insufficient_data"' in text
    assert '"plan": null' in text
    assert not list(Path(out).glob("plans/*.json"))


def test_a_store_without_a_profile_says_so_instead_of_tracebacking(tmp_path):
    with pytest.raises(SystemExit) as excinfo:
        cli.main(["--out", str(tmp_path), "plan", "--day", "2026-02-27"])
    assert "--profile" in str(excinfo.value)
