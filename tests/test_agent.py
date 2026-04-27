"""
Tests for guardrails and the agent's tool implementations.
Run with:  pytest tests/test_agent.py -v
"""

from __future__ import annotations

import pytest
from src.guardrails import validate_preferences, validate_k, GuardrailWarning
from src.agent import (
    _exec_evaluate_quality,
    _exec_adjust_preferences,
    _exec_rank_songs,
    _exec_retrieve_song_context,
)
from src.retriever import LoreDocument, SongLoreRetriever

# ── Sample catalog (mirrors the real CSV structure) ───────────────────────────

SAMPLE_SONGS = [
    {
        "id": 1, "title": "Sunrise City", "artist": "Neon Echo",
        "genre": "pop", "mood": "happy",
        "energy": 0.82, "tempo_bpm": 118.0, "valence": 0.84,
        "danceability": 0.79, "acousticness": 0.18,
    },
    {
        "id": 2, "title": "Midnight Coding", "artist": "LoRoom",
        "genre": "lofi", "mood": "chill",
        "energy": 0.42, "tempo_bpm": 78.0, "valence": 0.56,
        "danceability": 0.62, "acousticness": 0.71,
    },
    {
        "id": 3, "title": "Storm Runner", "artist": "Voltline",
        "genre": "rock", "mood": "intense",
        "energy": 0.91, "tempo_bpm": 152.0, "valence": 0.48,
        "danceability": 0.66, "acousticness": 0.10,
    },
]

# ── Guardrail tests ───────────────────────────────────────────────────────────

class TestValidatePreferences:
    def test_clean_prefs_pass_through(self):
        prefs = {"genre": "pop", "mood": "happy", "energy": 0.8}
        cleaned, warning = validate_preferences(prefs)
        assert cleaned["genre"] == "pop"
        assert cleaned["energy"] == 0.8
        assert not warning

    def test_energy_clamped_above_1(self):
        cleaned, warning = validate_preferences({"energy": 1.5})
        assert cleaned["energy"] == 1.0
        assert warning
        assert any("energy" in msg for msg in warning.messages)

    def test_energy_clamped_below_0(self):
        cleaned, warning = validate_preferences({"energy": -0.2})
        assert cleaned["energy"] == 0.0

    def test_unknown_genre_dropped(self):
        cleaned, warning = validate_preferences({"genre": "death-metal-experimental"})
        assert "genre" not in cleaned
        assert warning

    def test_unknown_mood_dropped(self):
        cleaned, warning = validate_preferences({"mood": "wistful-longing"})
        assert "mood" not in cleaned

    def test_tempo_clamped(self):
        cleaned, warning = validate_preferences({"tempo_bpm": 500})
        assert cleaned["tempo_bpm"] == 220
        assert warning

    def test_genre_normalised_to_lowercase(self):
        cleaned, _ = validate_preferences({"genre": "POP"})
        assert cleaned["genre"] == "pop"

    def test_strict_mode_raises_on_bad_input(self):
        with pytest.raises(ValueError):
            validate_preferences({"energy": 5.0}, strict=True)

    def test_none_values_skipped(self):
        cleaned, warning = validate_preferences({"genre": None, "energy": 0.5})
        assert "genre" not in cleaned
        assert not warning          # None is silently skipped, not a warning


class TestValidateK:
    def test_valid_k(self):
        assert validate_k(5) == 5

    def test_k_zero_clamped_to_1(self):
        assert validate_k(0) == 1

    def test_k_negative_clamped_to_1(self):
        assert validate_k(-3) == 1

    def test_k_too_large_clamped(self):
        assert validate_k(999) == 50

    def test_k_string_fallback(self):
        assert validate_k("bad") == 5


# ── evaluate_quality tests ────────────────────────────────────────────────────

class TestEvaluateQuality:
    def _make_recs(self, genres, scores=None):
        scores = scores or [3.5 - i * 0.1 for i in range(len(genres))]
        return [
            {"genre": g, "mood": "happy", "score": s, "title": f"Song {i}"}
            for i, (g, s) in enumerate(zip(genres, scores))
        ]

    def test_good_results_no_issues(self):
        recs = self._make_recs(["pop", "indie pop", "lofi", "rock", "jazz"])
        report = _exec_evaluate_quality(
            {"recommendations": recs, "preferences": {"genre": "pop"}}
        )
        assert report["quality"] == "good"
        assert not report["needs_refinement"]

    def test_low_top_score_triggers_refinement(self):
        recs = self._make_recs(["rock", "rock", "rock"], scores=[1.2, 0.9, 0.6])
        report = _exec_evaluate_quality(
            {"recommendations": recs, "preferences": {"genre": "pop"}}
        )
        assert report["needs_refinement"] is True
        assert any("score" in issue for issue in report["issues"])

    def test_genre_miss_triggers_refinement(self):
        recs = self._make_recs(["rock", "jazz", "blues"])
        report = _exec_evaluate_quality(
            {"recommendations": recs, "preferences": {"genre": "pop"}}
        )
        assert report["needs_refinement"] is True

    def test_empty_recs_needs_refinement(self):
        report = _exec_evaluate_quality(
            {"recommendations": [], "preferences": {}}
        )
        assert report["needs_refinement"] is True

    def test_diversity_computed(self):
        recs = self._make_recs(["pop", "pop", "pop", "pop"])
        report = _exec_evaluate_quality(
            {"recommendations": recs, "preferences": {}}
        )
        assert report["genre_diversity"] == 0.0     # all same genre → 0 entropy


# ── adjust_preferences tests ──────────────────────────────────────────────────

    def test_handles_missing_score_field_gracefully(self):
        """Regression: live eval caught Claude passing recs without 'score'."""
        recs = [
            {"genre": "synthwave", "mood": "moody", "title": "Night Drive Loop"},
            {"genre": "lofi",      "mood": "chill", "title": "Library Rain"},
        ]
        report = _exec_evaluate_quality(
            {"recommendations": recs, "preferences": {"genre": "synthwave"}}
        )
        # Must not raise; must surface the missing field as an issue.
        assert "missing" in " ".join(report["issues"]).lower()
        # Genre hit rate still computed correctly.
        assert report["genre_hit_rate"] == 0.5

    def test_handles_missing_mood_field_gracefully(self):
        """Regression: live eval caught Claude passing recs without 'mood'."""
        recs = [
            {"score": 3.0, "genre": "folk", "title": "Pine Needle Letters"},
            {"score": 2.5, "genre": "country"},
        ]
        report = _exec_evaluate_quality(
            {"recommendations": recs, "preferences": {"mood": "tender"}}
        )
        assert "missing" in " ".join(report["issues"]).lower()
        # Mood hit rate is 0 because the field is absent — but no crash.
        assert report["mood_hit_rate"] == 0

    def test_missing_fields_do_not_force_refinement(self):
        """Missing-field warnings are informational; they should not block
        the agent from progressing to retrieve_song_context + respond."""
        recs = [
            {"score": 3.5, "genre": "lofi"},                       # no mood
            {"score": 3.4, "genre": "lofi", "mood": "chill"},
        ]
        report = _exec_evaluate_quality(
            {"recommendations": recs, "preferences": {}}
        )
        # Should NOT need refinement just because a field was missing.
        assert report["needs_refinement"] is False
        assert report["quality"] == "good"

    def test_non_dict_recs_are_skipped(self):
        recs = [
            "not a dict",
            None,
            {"score": 3.0, "genre": "pop", "mood": "happy"},
        ]
        report = _exec_evaluate_quality(
            {"recommendations": recs, "preferences": {}}
        )
        assert report["result_count"] == 1
        assert any("skipped" in i for i in report["issues"])

    def test_all_malformed_returns_empty_quality(self):
        report = _exec_evaluate_quality(
            {"recommendations": ["str", None, 42], "preferences": {}}
        )
        assert report["quality"] == "empty"
        assert report["needs_refinement"] is True

    def test_non_numeric_score_falls_back_to_zero(self):
        recs = [
            {"score": "not-a-number", "genre": "rock", "mood": "intense"},
        ]
        report = _exec_evaluate_quality(
            {"recommendations": recs, "preferences": {}}
        )
        assert report["top_score"] == 0


class TestAdjustPreferences:
    def test_drop_genre_removes_genre(self):
        prefs = {"genre": "pop", "mood": "happy", "energy": 0.8}
        result = _exec_adjust_preferences(
            {"current_preferences": prefs, "strategy": "drop_genre"}
        )
        adj = result["adjusted_preferences"]
        assert "genre" not in adj
        assert adj.get("mood") == "happy"   # mood kept

    def test_drop_mood_removes_mood(self):
        prefs = {"genre": "pop", "mood": "happy"}
        result = _exec_adjust_preferences(
            {"current_preferences": prefs, "strategy": "drop_mood"}
        )
        assert "mood" not in result["adjusted_preferences"]

    def test_drop_all_categorical(self):
        prefs = {"genre": "pop", "mood": "happy", "energy": 0.8}
        result = _exec_adjust_preferences(
            {"current_preferences": prefs, "strategy": "drop_all_categorical"}
        )
        adj = result["adjusted_preferences"]
        assert "genre" not in adj
        assert "mood" not in adj
        assert "energy" in adj

    def test_relax_numeric_moves_toward_neutral(self):
        prefs = {"energy": 0.9, "valence": 0.1}
        result = _exec_adjust_preferences(
            {"current_preferences": prefs, "strategy": "relax_numeric"}
        )
        adj = result["adjusted_preferences"]
        # 0.9 → 0.9 + (0.5 - 0.9)*0.3 = 0.9 - 0.12 = 0.78
        assert abs(adj["energy"] - 0.78) < 0.01
        # 0.1 → 0.1 + (0.5 - 0.1)*0.3 = 0.1 + 0.12 = 0.22
        assert abs(adj["valence"] - 0.22) < 0.01


# ── rank_songs integration test ───────────────────────────────────────────────

class TestRankSongs:
    def test_returns_sorted_results(self):
        args = {"preferences": {"genre": "pop", "mood": "happy", "energy": 0.8}, "k": 3}
        results = _exec_rank_songs(args, SAMPLE_SONGS)
        assert len(results) <= 3
        scores = [r["score"] for r in results]
        assert scores == sorted(scores, reverse=True)

    def test_k_respected(self):
        args = {"preferences": {"genre": "pop"}, "k": 1}
        results = _exec_rank_songs(args, SAMPLE_SONGS)
        assert len(results) == 1

    def test_k_zero_returns_empty(self):
        # validate_k clamps 0 → 1, so we get 1 result; just check no crash
        args = {"preferences": {}, "k": 0}
        results = _exec_rank_songs(args, SAMPLE_SONGS)
        assert isinstance(results, list)

    def test_result_has_required_keys(self):
        args = {"preferences": {"genre": "lofi"}, "k": 2}
        results = _exec_rank_songs(args, SAMPLE_SONGS)
        for r in results:
            for key in ("id", "title", "artist", "genre", "mood", "score", "reasons"):
                assert key in r, f"missing key: {key}"


# ── retrieve_song_context tests ───────────────────────────────────────────────

@pytest.fixture
def tiny_retriever(tmp_path):
    """A 3-doc TF-IDF retriever for offline tool-executor tests.

    Synthetic ``Path`` objects are used so ``LoreDocument.path.name`` works
    inside the retriever — the files don't need to exist on disk because
    the retriever only reads the in-memory ``text`` field.
    """
    docs = [
        LoreDocument(
            song_id=1,
            path=tmp_path / "01_alpha.md",
            text="Alpha is a bright pop track with shimmering synths and joyful hooks.",
        ),
        LoreDocument(
            song_id=2,
            path=tmp_path / "02_beta.md",
            text="Beta is a hushed lofi instrumental with vinyl crackle and sleepy piano.",
        ),
        LoreDocument(
            song_id=3,
            path=tmp_path / "03_gamma.md",
            text="Gamma is a furious metal anthem with drop-tuned guitars and blast-beat drums.",
        ),
    ]
    return SongLoreRetriever(docs)


class TestRetrieveSongContextExec:
    def test_happy_path(self, tiny_retriever):
        out = _exec_retrieve_song_context(
            {"query": "vinyl crackle hushed lofi", "song_ids": [1, 2, 3], "top_k": 3},
            tiny_retriever,
        )
        assert out["count"] == 3
        assert "warning" not in out
        assert out["passages"][0]["song_id"] == 2  # lofi/vinyl wins

    def test_empty_query_returns_warning(self, tiny_retriever):
        out = _exec_retrieve_song_context(
            {"query": "", "song_ids": [1, 2]}, tiny_retriever
        )
        assert out["count"] == 0
        assert out["passages"] == []
        assert "non-empty" in out["warning"]

    def test_song_ids_must_be_list(self, tiny_retriever):
        out = _exec_retrieve_song_context(
            {"query": "anything", "song_ids": "1,2,3"}, tiny_retriever
        )
        assert out["count"] == 0
        assert "list" in out["warning"]

    def test_mixed_valid_and_invalid_ids(self, tiny_retriever):
        out = _exec_retrieve_song_context(
            {"query": "bright pop", "song_ids": [1, "abc", None, 2]},
            tiny_retriever,
        )
        assert {p["song_id"] for p in out["passages"]} == {1, 2}
        assert out["rejected_song_ids"] == ["abc", None]

    def test_no_valid_ids_returns_warning(self, tiny_retriever):
        out = _exec_retrieve_song_context(
            {"query": "anything", "song_ids": ["abc", None, "xyz"]},
            tiny_retriever,
        )
        assert out["count"] == 0
        assert "no valid integer song_ids" in out["warning"]

    def test_top_k_clamped_high(self, tiny_retriever):
        out = _exec_retrieve_song_context(
            {"query": "music", "song_ids": [1, 2, 3], "top_k": 999},
            tiny_retriever,
        )
        # tiny corpus has 3 docs; the clamp prevents more than 10 ever being asked
        assert out["count"] <= 10

    def test_top_k_invalid_falls_back_to_default(self, tiny_retriever):
        out = _exec_retrieve_song_context(
            {"query": "music", "song_ids": [1, 2, 3], "top_k": "not-a-number"},
            tiny_retriever,
        )
        assert out["count"] >= 1  # didn't crash, returned something

    def test_unknown_song_ids_returns_warning(self, tiny_retriever):
        out = _exec_retrieve_song_context(
            {"query": "anything", "song_ids": [99, 100]}, tiny_retriever
        )
        assert out["count"] == 0
        assert "no lore retrieved" in out["warning"]

    def test_to_dict_payload_is_json_serialisable(self, tiny_retriever):
        import json
        out = _exec_retrieve_song_context(
            {"query": "bright pop synths", "song_ids": [1], "top_k": 1},
            tiny_retriever,
        )
        # The agent serialises tool output via json.dumps before returning to the LLM
        json.dumps(out)

