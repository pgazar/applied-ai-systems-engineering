"""
Tests for the evaluation harness metrics (eval/metrics.py).

These are pure-function tests — no API calls, no LLM, deterministic.
The most important assertion in this file is the
:meth:`CaseResult.passed` rule: a case must FAIL when ``retrieval_called``
is False, even if every other check passes.  That is what wires the eval
harness to the rubric's "feature must meaningfully change behavior" gate.
"""

from __future__ import annotations

from typing import List

import pytest

from eval.metrics import (
    CaseResult,
    aggregate,
    extract_top_k_from_trace,
    genre_hit,
    lore_grounded,
    mood_hit,
    retrieval_called,
    song_id_hit,
)


# ── Helpers ──────────────────────────────────────────────────────────────────


def _song(song_id: int, title: str, genre: str, mood: str) -> dict:
    return {"id": song_id, "title": title, "genre": genre, "mood": mood}


def _make_result(**overrides) -> CaseResult:
    """Build a CaseResult with sensible defaults for tests."""
    defaults = dict(
        case_id="test",
        request="test request",
        description="test description",
        response="test response",
        iterations=5,
        tool_calls=4,
        elapsed_s=10.0,
        error=None,
        retrieval_called=True,
        genre_hit=True,
        mood_hit=True,
        song_id_hit=True,
        lore_grounded=True,
        top_k=[_song(1, "A", "lofi", "chill")],
    )
    defaults.update(overrides)
    return CaseResult(**defaults)


# ── retrieval_called ─────────────────────────────────────────────────────────


class TestRetrievalCalled:
    def test_present_in_trace(self) -> None:
        trace = [{"tool": "rank_songs"}, {"tool": "retrieve_song_context"}]
        assert retrieval_called(trace) is True

    def test_absent_from_trace(self) -> None:
        trace = [{"tool": "rank_songs"}, {"tool": "evaluate_quality"}]
        assert retrieval_called(trace) is False

    def test_empty_trace(self) -> None:
        assert retrieval_called([]) is False

    def test_handles_malformed_entry(self) -> None:
        # entry without "tool" key shouldn't crash
        trace = [{"input": {}}, {"tool": "retrieve_song_context"}]
        assert retrieval_called(trace) is True


# ── extract_top_k_from_trace ─────────────────────────────────────────────────


class TestExtractTopK:
    def test_returns_top_k_from_only_rank_songs_call(self) -> None:
        ranking = [_song(1, "A", "lofi", "chill"), _song(2, "B", "pop", "happy")]
        trace = [{"tool": "rank_songs", "output": ranking}]
        assert extract_top_k_from_trace(trace, k=2) == ranking

    def test_walks_backwards_to_latest_rank(self) -> None:
        first = [_song(1, "old", "lofi", "chill")]
        latest = [_song(99, "newest", "rock", "intense")]
        trace = [
            {"tool": "rank_songs", "output": first},
            {"tool": "evaluate_quality", "output": {}},
            {"tool": "rank_songs", "output": latest},
        ]
        assert extract_top_k_from_trace(trace, k=1) == latest

    def test_respects_k(self) -> None:
        ranking = [_song(i, f"S{i}", "lofi", "chill") for i in range(10)]
        trace = [{"tool": "rank_songs", "output": ranking}]
        assert len(extract_top_k_from_trace(trace, k=3)) == 3

    def test_no_rank_songs_returns_empty(self) -> None:
        trace = [{"tool": "parse_preferences", "output": {}}]
        assert extract_top_k_from_trace(trace, k=3) == []

    def test_non_list_output_returns_empty(self) -> None:
        trace = [{"tool": "rank_songs", "output": "not a list"}]
        assert extract_top_k_from_trace(trace, k=3) == []


# ── Hit checks ───────────────────────────────────────────────────────────────


class TestHitChecks:
    @pytest.fixture
    def top3(self) -> List[dict]:
        return [
            _song(1, "A", "lofi", "chill"),
            _song(2, "B", "ambient", "chill"),
            _song(3, "C", "jazz", "relaxed"),
        ]

    def test_genre_hit_any_of(self, top3) -> None:
        assert genre_hit(top3, frozenset({"lofi"})) is True
        assert genre_hit(top3, frozenset({"jazz", "blues"})) is True
        assert genre_hit(top3, frozenset({"metal"})) is False

    def test_genre_hit_none_skips(self, top3) -> None:
        assert genre_hit(top3, None) is True

    def test_mood_hit(self, top3) -> None:
        assert mood_hit(top3, frozenset({"chill"})) is True
        assert mood_hit(top3, frozenset({"intense"})) is False

    def test_song_id_hit(self, top3) -> None:
        assert song_id_hit(top3, frozenset({2})) is True
        assert song_id_hit(top3, frozenset({99})) is False
        assert song_id_hit(top3, None) is True

    def test_empty_top_k_fails_when_check_active(self) -> None:
        assert genre_hit([], frozenset({"pop"})) is False
        # but None still skips
        assert genre_hit([], None) is True


# ── lore_grounded ────────────────────────────────────────────────────────────


class TestLoreGrounded:
    def test_keyword_present_case_insensitive(self) -> None:
        text = "this song has a great BOOM-BAP drum loop"
        assert lore_grounded(text, ("boom-bap", "rain")) is True

    def test_partial_substring_matches(self) -> None:
        text = "the four-on-the-floor pulse drives the dance floor"
        assert lore_grounded(text, ("dance floor",)) is True

    def test_no_keyword_present(self) -> None:
        assert lore_grounded("just a generic answer", ("boom-bap", "rain")) is False

    def test_empty_response_fails(self) -> None:
        assert lore_grounded("", ("boom-bap",)) is False

    def test_none_keywords_skip(self) -> None:
        assert lore_grounded("anything", None) is True
        assert lore_grounded("", None) is True

    def test_keyword_with_uppercase_in_keyword(self) -> None:
        # Keyword is uppercase, response is mixed
        text = "rolling Hammond organ and weeping guitar"
        assert lore_grounded(text, ("HAMMOND",)) is True


# ── CaseResult.passed ────────────────────────────────────────────────────────


class TestCaseResultPassed:
    def test_all_checks_pass_with_retrieval(self) -> None:
        assert _make_result().passed is True

    def test_missing_retrieval_fails_even_if_all_else_passes(self) -> None:
        # The critical RAG-integration rule from the rubric.
        r = _make_result(retrieval_called=False)
        assert r.passed is False

    def test_error_fails_regardless(self) -> None:
        r = _make_result(error="BOOM")
        assert r.passed is False

    def test_genre_miss_fails(self) -> None:
        assert _make_result(genre_hit=False).passed is False

    def test_lore_miss_fails(self) -> None:
        assert _make_result(lore_grounded=False).passed is False

    def test_to_dict_is_serialisable(self) -> None:
        import json
        r = _make_result()
        json.dumps(r.to_dict())  # should not raise


# ── aggregate ────────────────────────────────────────────────────────────────


class TestAggregate:
    def test_empty_results_returns_zero_metrics(self) -> None:
        agg = aggregate([])
        assert agg["case_count"] == 0
        assert agg["pass_rate"] == 0.0
        assert agg["retrieval_call_rate"] == 0.0

    def test_all_pass(self) -> None:
        results = [_make_result(case_id=str(i)) for i in range(4)]
        agg = aggregate(results)
        assert agg["case_count"] == 4
        assert agg["passed"] == 4
        assert agg["pass_rate"] == 1.0
        assert agg["retrieval_call_rate"] == 1.0

    def test_mixed_pass_fail(self) -> None:
        results = [
            _make_result(case_id="ok"),
            _make_result(case_id="no_retrieval", retrieval_called=False),
            _make_result(case_id="no_lore", lore_grounded=False),
        ]
        agg = aggregate(results)
        assert agg["case_count"] == 3
        assert agg["passed"] == 1            # only the first
        assert agg["pass_rate"] == round(1 / 3, 3)
        assert agg["retrieval_call_rate"] == round(2 / 3, 3)
        assert agg["lore_grounded_rate"] == round(2 / 3, 3)

    def test_error_counted(self) -> None:
        results = [
            _make_result(),
            _make_result(error="boom", retrieval_called=False),
        ]
        agg = aggregate(results)
        assert agg["errors"] == 1
        assert agg["passed"] == 1

    def test_means_are_averages(self) -> None:
        results = [
            _make_result(iterations=4, tool_calls=3, elapsed_s=10.0),
            _make_result(iterations=8, tool_calls=7, elapsed_s=20.0),
        ]
        agg = aggregate(results)
        assert agg["mean_iterations"] == 6.0
        assert agg["mean_tool_calls"] == 5.0
        assert agg["mean_latency_s"] == 15.0
