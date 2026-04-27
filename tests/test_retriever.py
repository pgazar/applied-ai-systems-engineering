"""
Tests for the TF-IDF retriever (src/retriever.py).

Uses ``tmp_path`` to build small, deterministic lore corpora rather than
depending on the real ``data/song_lore`` directory — keeps these tests
isolated from content edits to the production knowledge base.
"""

from __future__ import annotations

from pathlib import Path

import pytest

from src.retriever import (
    LoreDocument,
    SongLoreRetriever,
    load_lore_documents,
)


# ── Fixtures ─────────────────────────────────────────────────────────────────


@pytest.fixture
def tiny_lore_dir(tmp_path: Path) -> Path:
    """Three valid lore files plus one decoy with no id prefix."""
    (tmp_path / "01_alpha.md").write_text(
        "Alpha is a bright pop track with shimmering synths and joyful hooks.",
        encoding="utf-8",
    )
    (tmp_path / "02_beta.md").write_text(
        "Beta is a hushed lofi instrumental with vinyl crackle and sleepy piano.",
        encoding="utf-8",
    )
    (tmp_path / "03_gamma.md").write_text(
        "Gamma is a furious metal anthem with drop-tuned guitars and blast-beat drums.",
        encoding="utf-8",
    )
    (tmp_path / "no_prefix.md").write_text("This should be skipped.", encoding="utf-8")
    (tmp_path / "04_empty.md").write_text("   ", encoding="utf-8")  # whitespace only
    return tmp_path


# ── LoreDocument ─────────────────────────────────────────────────────────────


class TestLoreDocument:
    def test_snippet_short_text_unchanged(self, tmp_path: Path) -> None:
        doc = LoreDocument(song_id=1, path=tmp_path / "x.md", text="short text")
        assert doc.snippet == "short text"
        assert "…" not in doc.snippet

    def test_snippet_long_text_truncated(self, tmp_path: Path) -> None:
        long = "word " * 200
        doc = LoreDocument(song_id=1, path=tmp_path / "x.md", text=long)
        assert len(doc.snippet) == 241  # 240 chars + ellipsis
        assert doc.snippet.endswith("…")

    def test_snippet_flattens_whitespace(self, tmp_path: Path) -> None:
        text = "line one\n  line two\n\nline three"
        doc = LoreDocument(song_id=1, path=tmp_path / "x.md", text=text)
        assert "\n" not in doc.snippet
        assert doc.snippet == "line one line two line three"


# ── load_lore_documents ──────────────────────────────────────────────────────


class TestLoadLoreDocuments:
    def test_loads_files_with_id_prefix(self, tiny_lore_dir: Path) -> None:
        docs = load_lore_documents(tiny_lore_dir)
        ids = [d.song_id for d in docs]
        assert ids == [1, 2, 3]  # sorted by id; decoys skipped

    def test_skips_files_without_id_prefix(self, tiny_lore_dir: Path) -> None:
        docs = load_lore_documents(tiny_lore_dir)
        assert all(d.path.name != "no_prefix.md" for d in docs)

    def test_skips_empty_files(self, tiny_lore_dir: Path) -> None:
        docs = load_lore_documents(tiny_lore_dir)
        assert all(d.song_id != 4 for d in docs)

    def test_missing_dir_raises(self, tmp_path: Path) -> None:
        with pytest.raises(FileNotFoundError):
            load_lore_documents(tmp_path / "does-not-exist")

    def test_empty_dir_returns_empty(self, tmp_path: Path) -> None:
        docs = load_lore_documents(tmp_path)
        assert docs == []


# ── SongLoreRetriever ────────────────────────────────────────────────────────


class TestSongLoreRetriever:
    def test_build_from_documents(self, tiny_lore_dir: Path) -> None:
        retriever = SongLoreRetriever.from_directory(tiny_lore_dir)
        assert retriever.size == 3
        assert retriever.song_ids == [1, 2, 3]

    def test_build_with_zero_documents_raises(self) -> None:
        with pytest.raises(ValueError):
            SongLoreRetriever([])

    def test_retrieve_basic_query(self, tiny_lore_dir: Path) -> None:
        retriever = SongLoreRetriever.from_directory(tiny_lore_dir)
        hits = retriever.retrieve("hushed lofi vinyl crackle", top_k=3)
        assert len(hits) == 3
        # Beta (id=2) is the only lofi/vinyl doc → should top the ranking
        assert hits[0].song_id == 2
        assert hits[0].score > 0
        # Lower-ranked docs should have non-negative scores
        assert all(h.score >= 0 for h in hits)

    def test_retrieve_filters_by_song_ids(self, tiny_lore_dir: Path) -> None:
        retriever = SongLoreRetriever.from_directory(tiny_lore_dir)
        hits = retriever.retrieve("anything", song_ids=[1, 3], top_k=5)
        returned_ids = {h.song_id for h in hits}
        assert returned_ids.issubset({1, 3})
        assert 2 not in returned_ids

    def test_retrieve_empty_query_returns_empty(self, tiny_lore_dir: Path) -> None:
        retriever = SongLoreRetriever.from_directory(tiny_lore_dir)
        assert retriever.retrieve("", top_k=3) == []
        assert retriever.retrieve("   ", top_k=3) == []

    def test_retrieve_top_k_zero_returns_empty(self, tiny_lore_dir: Path) -> None:
        retriever = SongLoreRetriever.from_directory(tiny_lore_dir)
        assert retriever.retrieve("pop", top_k=0) == []
        assert retriever.retrieve("pop", top_k=-1) == []

    def test_retrieve_unknown_song_ids_returns_empty(self, tiny_lore_dir: Path) -> None:
        retriever = SongLoreRetriever.from_directory(tiny_lore_dir)
        assert retriever.retrieve("anything", song_ids=[999, 1000], top_k=3) == []

    def test_retrieve_mixed_ids_keeps_known(self, tiny_lore_dir: Path) -> None:
        retriever = SongLoreRetriever.from_directory(tiny_lore_dir)
        hits = retriever.retrieve("anything", song_ids=[1, 999, 2], top_k=5)
        assert {h.song_id for h in hits} == {1, 2}

    def test_retrieve_top_k_caps_results(self, tiny_lore_dir: Path) -> None:
        retriever = SongLoreRetriever.from_directory(tiny_lore_dir)
        hits = retriever.retrieve("pop lofi metal", top_k=2)
        assert len(hits) == 2

    def test_retrieve_results_sorted_descending(self, tiny_lore_dir: Path) -> None:
        retriever = SongLoreRetriever.from_directory(tiny_lore_dir)
        hits = retriever.retrieve("pop lofi metal joyful", top_k=3)
        scores = [h.score for h in hits]
        assert scores == sorted(scores, reverse=True)

    def test_retrieval_hit_to_dict_serialisable(self, tiny_lore_dir: Path) -> None:
        import json

        retriever = SongLoreRetriever.from_directory(tiny_lore_dir)
        hits = retriever.retrieve("pop bright synths", top_k=1)
        assert hits, "expected at least one hit"
        # to_dict() output must be JSON-serialisable for the tool result
        json.dumps(hits[0].to_dict())
