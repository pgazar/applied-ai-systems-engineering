"""
TF-IDF retriever over per-song lore documents.
================================================

Each song in `data/songs.csv` has a companion blurb in `data/song_lore/<id>_*.md`
that describes vibe, instrumentation, lyrical theme, and listening context.
The agent calls :class:`SongLoreRetriever` to ground its final response in
real song descriptions instead of relying purely on numeric scores.

Design choices
--------------
* TF-IDF (1-2 grams) with sublinear term-frequency scaling.
* Cosine similarity over a dense (small catalog) → sparse matrix.
* Built once per agent instance; queries are stateless and cheap.
* Pure CPU, no network, no model download — keeps the eval harness fast
  and the homework reproducible.
"""

from __future__ import annotations

import re
from dataclasses import dataclass, field
from pathlib import Path
from typing import Dict, Iterable, List, Optional, Sequence, Tuple

from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics.pairwise import cosine_similarity

from .logger import get_logger

logger = get_logger(__name__)


# ── Paths ────────────────────────────────────────────────────────────────────

DEFAULT_LORE_DIR: Path = (
    Path(__file__).resolve().parent.parent / "data" / "song_lore"
)

# Filenames must start with the song id, e.g. "01_sunrise_city.md"
_FILENAME_RE = re.compile(r"^(\d+)_")


# ── Data classes ─────────────────────────────────────────────────────────────


@dataclass(frozen=True)
class LoreDocument:
    """A single song lore blurb loaded from disk."""

    song_id: int
    path: Path
    text: str

    @property
    def snippet(self) -> str:
        """A flattened, truncated preview suitable for prompt injection."""
        flat = " ".join(self.text.split())
        return flat[:240] + ("…" if len(flat) > 240 else "")


@dataclass
class RetrievalHit:
    """One result returned by :meth:`SongLoreRetriever.retrieve`."""

    song_id: int
    score: float
    snippet: str
    text: str
    source: str

    def to_dict(self) -> Dict:
        """Serialisable form for tool-call results."""
        return {
            "song_id": self.song_id,
            "score": self.score,
            "snippet": self.snippet,
            "text": self.text,
            "source": self.source,
        }


# ── Loading ──────────────────────────────────────────────────────────────────


def _parse_song_id(filename: str) -> Optional[int]:
    match = _FILENAME_RE.match(filename)
    if not match:
        return None
    try:
        return int(match.group(1))
    except ValueError:
        return None


def load_lore_documents(lore_dir: Path | str = DEFAULT_LORE_DIR) -> List[LoreDocument]:
    """Read every ``*.md`` file in ``lore_dir`` whose name starts with ``<id>_``.

    Empty files and unparseable filenames are skipped with a warning. The
    return order is sorted by song id for deterministic indexing.
    """
    lore_dir = Path(lore_dir)
    if not lore_dir.exists():
        raise FileNotFoundError(f"Lore directory not found: {lore_dir}")

    documents: List[LoreDocument] = []
    for path in sorted(lore_dir.glob("*.md")):
        song_id = _parse_song_id(path.name)
        if song_id is None:
            logger.warning(
                "skipping lore file %s — filename must start with '<id>_'", path.name
            )
            continue
        text = path.read_text(encoding="utf-8").strip()
        if not text:
            logger.warning("skipping lore file %s — empty contents", path.name)
            continue
        documents.append(LoreDocument(song_id=song_id, path=path, text=text))

    logger.info(
        "lore_load | count=%d source=%s", len(documents), lore_dir
    )
    return documents


# ── Retriever ────────────────────────────────────────────────────────────────


class SongLoreRetriever:
    """Lightweight TF-IDF retriever over song lore blurbs.

    Build once at startup, query many times. The retriever is deterministic
    and pure-CPU, which makes it safe to call inside the evaluation harness.

    Parameters
    ----------
    documents : sequence of :class:`LoreDocument`
        Pre-loaded lore documents. Must be non-empty.
    ngram_range : tuple of int
        Passed to :class:`TfidfVectorizer`. Default ``(1, 2)`` so short
        phrases like "late night" or "high energy" can match.
    min_df : int
        Minimum document frequency. ``1`` keeps every term — appropriate
        for an 18-doc corpus.
    """

    def __init__(
        self,
        documents: Sequence[LoreDocument],
        *,
        ngram_range: Tuple[int, int] = (1, 2),
        min_df: int = 1,
    ) -> None:
        if not documents:
            raise ValueError("Cannot build SongLoreRetriever with zero documents")

        self._documents: List[LoreDocument] = list(documents)
        self._id_to_index: Dict[int, int] = {
            doc.song_id: i for i, doc in enumerate(self._documents)
        }

        self._vectorizer = TfidfVectorizer(
            lowercase=True,
            stop_words="english",
            ngram_range=ngram_range,
            min_df=min_df,
            sublinear_tf=True,
        )
        self._matrix = self._vectorizer.fit_transform(
            doc.text for doc in self._documents
        )

        logger.info(
            "retriever_ready | docs=%d vocab=%d ngrams=%s",
            self._matrix.shape[0],
            self._matrix.shape[1],
            ngram_range,
        )

    @classmethod
    def from_directory(
        cls,
        lore_dir: Path | str = DEFAULT_LORE_DIR,
        **kwargs,
    ) -> "SongLoreRetriever":
        """Convenience constructor: load + build in one call."""
        return cls(load_lore_documents(lore_dir), **kwargs)

    # ── Properties ──────────────────────────────────────────────────────────

    @property
    def size(self) -> int:
        """Number of indexed documents."""
        return len(self._documents)

    @property
    def song_ids(self) -> List[int]:
        """All song ids known to this retriever, in index order."""
        return [doc.song_id for doc in self._documents]

    # ── Queries ─────────────────────────────────────────────────────────────

    def retrieve(
        self,
        query: str,
        song_ids: Optional[Iterable[int]] = None,
        top_k: int = 3,
    ) -> List[RetrievalHit]:
        """Rank lore docs against ``query`` by cosine similarity.

        Parameters
        ----------
        query : str
            Free-text query. Typically the user's request, optionally enriched
            with parsed preference values (e.g. ``"chill late-night studying lofi"``).
        song_ids : iterable of int, optional
            If provided, restrict scoring to docs whose ``song_id`` is in this
            set. The common pattern is to pass the top-K from the recommender
            so the agent only grounds its response in songs it's actually
            about to suggest.
        top_k : int
            Maximum number of hits to return. Values ``<= 0`` return ``[]``.

        Returns
        -------
        list of :class:`RetrievalHit`
            Sorted by descending similarity. Empty list on empty query, empty
            candidate set, or ``top_k <= 0``.
        """
        if not query or not query.strip():
            logger.warning("retrieve | empty query — returning no hits")
            return []
        if top_k <= 0:
            return []

        try:
            query_vec = self._vectorizer.transform([query])
        except Exception as exc:  # defensive: vectorizer rarely raises
            logger.error("retrieve | TF-IDF transform failed: %s", exc)
            return []

        # Resolve candidate document indices
        if song_ids is None:
            candidate_indices = list(range(len(self._documents)))
            missing: List[int] = []
        else:
            requested = list(dict.fromkeys(int(s) for s in song_ids))
            candidate_indices = [
                self._id_to_index[s] for s in requested if s in self._id_to_index
            ]
            missing = [s for s in requested if s not in self._id_to_index]

        if missing:
            logger.warning("retrieve | song_ids missing from index: %s", missing)
        if not candidate_indices:
            return []

        # Cosine similarity over the candidate sub-matrix only
        sub_matrix = self._matrix[candidate_indices]
        sims = cosine_similarity(query_vec, sub_matrix).ravel()

        ranked: List[Tuple[int, float]] = sorted(
            zip(candidate_indices, sims),
            key=lambda pair: pair[1],
            reverse=True,
        )[:top_k]

        hits: List[RetrievalHit] = []
        for idx, sim in ranked:
            doc = self._documents[idx]
            hits.append(
                RetrievalHit(
                    song_id=doc.song_id,
                    score=float(round(float(sim), 4)),
                    snippet=doc.snippet,
                    text=doc.text,
                    source=doc.path.name,
                )
            )

        logger.info(
            "retrieve | query=%r candidates=%d returned=%d top_score=%.3f",
            query[:60],
            len(candidate_indices),
            len(hits),
            hits[0].score if hits else 0.0,
        )
        return hits
