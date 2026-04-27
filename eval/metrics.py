"""
Pure-function metrics for the RhythmPulse evaluation harness.
=============================================================

These functions never call the LLM.  They operate on the agent's tool
trace and final text response, which makes the eval fully reproducible
and free to re-run after the (paid) agent calls have produced their
results.

Why no LLM-as-judge?  Two reasons:

1. **Determinism.**  Keyword-based grounding checks are reproducible
   across runs, which is what a homework "reliability" rubric rewards.
2. **Vocabulary control.**  We wrote the lore documents, so we know
   exactly which phrases would only appear if the lore was actually
   retrieved and used.  An LLM-judge adds cost and noise without giving
   us a stronger signal at this catalog size.  (Listed as future work.)
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any, Dict, Iterable, List, Optional, Tuple


# ── Trace inspection ─────────────────────────────────────────────────────────


def retrieval_called(tool_trace: List[Dict]) -> bool:
    """True if the agent invoked ``retrieve_song_context`` at least once.

    This is the *critical* RAG-integration check from the rubric: the
    feature must meaningfully change behavior, not just sit alongside.
    A run with ``retrieval_called == False`` is automatically a fail
    regardless of how good the recommendation looks.
    """
    return any(tc.get("tool") == "retrieve_song_context" for tc in tool_trace)


def extract_top_k_from_trace(tool_trace: List[Dict], k: int = 3) -> List[Dict]:
    """Return the top-k recommendations from the LAST ``rank_songs`` call.

    The agent may rank multiple times when ``adjust_preferences`` fires,
    so we walk the trace backwards to find the most recent ranking — that
    is the one that actually informs the final response.
    """
    for tc in reversed(tool_trace):
        if tc.get("tool") == "rank_songs":
            output = tc.get("output", [])
            if isinstance(output, list):
                return output[:k]
            return []
    return []


# ── Per-case metric checks ───────────────────────────────────────────────────


def _any_of(values: Iterable, expected: Optional[frozenset]) -> bool:
    """Helper.  ``expected is None`` means 'skip this check' → returns True."""
    if expected is None:
        return True
    return any(v in expected for v in values)


def genre_hit(top_k: List[Dict], expected: Optional[frozenset]) -> bool:
    """At least one top-k genre is in the acceptable set."""
    return _any_of((s.get("genre") for s in top_k), expected)


def mood_hit(top_k: List[Dict], expected: Optional[frozenset]) -> bool:
    """At least one top-k mood is in the acceptable set."""
    return _any_of((s.get("mood") for s in top_k), expected)


def song_id_hit(top_k: List[Dict], expected: Optional[frozenset]) -> bool:
    """At least one top-k song id is in the acceptable set."""
    return _any_of((s.get("id") for s in top_k), expected)


def lore_grounded(
    response_text: str,
    must_mention_any: Optional[Tuple[str, ...]],
) -> bool:
    """True if at least one expected phrase appears in the response.

    Case-insensitive substring match.  ``must_mention_any is None`` skips
    the check (used for cases where lore-grounding cannot be evaluated
    via keyword matching, e.g. honest no-match responses).
    """
    if must_mention_any is None:
        return True
    if not response_text:
        return False
    text = response_text.lower()
    return any(kw.lower() in text for kw in must_mention_any)


# ── Per-case result + aggregation ────────────────────────────────────────────


@dataclass
class CaseResult:
    """Outcome of one evaluation case."""

    case_id: str
    request: str
    description: str
    response: str
    iterations: int
    tool_calls: int
    elapsed_s: float
    error: Optional[str]
    retrieval_called: bool
    genre_hit: bool
    mood_hit: bool
    song_id_hit: bool
    lore_grounded: bool
    top_k: List[Dict] = field(default_factory=list)

    @property
    def passed(self) -> bool:
        """A case passes when:

        * the agent did not raise
        * it actually invoked the RAG step (``retrieve_song_context``)
        * every non-skipped genre/mood/song_id/lore check passes.
        """
        if self.error:
            return False
        if not self.retrieval_called:
            return False
        return (
            self.genre_hit
            and self.mood_hit
            and self.song_id_hit
            and self.lore_grounded
        )

    def to_dict(self) -> Dict[str, Any]:
        """Serializable form for the JSON report."""
        return {
            "case_id": self.case_id,
            "request": self.request,
            "description": self.description,
            "response": self.response,
            "iterations": self.iterations,
            "tool_calls": self.tool_calls,
            "elapsed_s": self.elapsed_s,
            "error": self.error,
            "passed": self.passed,
            "metrics": {
                "retrieval_called": self.retrieval_called,
                "genre_hit": self.genre_hit,
                "mood_hit": self.mood_hit,
                "song_id_hit": self.song_id_hit,
                "lore_grounded": self.lore_grounded,
            },
            "top_k": self.top_k,
        }


def aggregate(results: List[CaseResult]) -> Dict[str, Any]:
    """Compute summary statistics across a list of :class:`CaseResult`."""
    if not results:
        return {
            "case_count": 0,
            "passed": 0,
            "pass_rate": 0.0,
            "errors": 0,
            "retrieval_call_rate": 0.0,
            "genre_hit_rate": 0.0,
            "mood_hit_rate": 0.0,
            "song_id_hit_rate": 0.0,
            "lore_grounded_rate": 0.0,
            "mean_iterations": 0.0,
            "mean_tool_calls": 0.0,
            "mean_latency_s": 0.0,
        }

    n = len(results)
    passed = sum(1 for r in results if r.passed)
    errors = sum(1 for r in results if r.error)

    return {
        "case_count": n,
        "passed": passed,
        "pass_rate": round(passed / n, 3),
        "errors": errors,
        "retrieval_call_rate": round(
            sum(1 for r in results if r.retrieval_called) / n, 3
        ),
        "genre_hit_rate": round(sum(1 for r in results if r.genre_hit) / n, 3),
        "mood_hit_rate": round(sum(1 for r in results if r.mood_hit) / n, 3),
        "song_id_hit_rate": round(
            sum(1 for r in results if r.song_id_hit) / n, 3
        ),
        "lore_grounded_rate": round(
            sum(1 for r in results if r.lore_grounded) / n, 3
        ),
        "mean_iterations": round(sum(r.iterations for r in results) / n, 2),
        "mean_tool_calls": round(sum(r.tool_calls for r in results) / n, 2),
        "mean_latency_s": round(sum(r.elapsed_s for r in results) / n, 2),
    }
