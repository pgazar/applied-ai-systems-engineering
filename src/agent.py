"""
RhythmPulse Agentic Workflow
============================

The agent receives a free-text music request, then drives a plan→act→check
loop using five tools:

  1. parse_preferences      – NL → structured preference dict
  2. rank_songs             – score + rank catalog against those prefs
  3. evaluate_quality       – measure diversity, score strength, genre coverage
  4. adjust_preferences     – loosen/shift prefs if quality is poor, then retry
  5. retrieve_song_context  – TF-IDF lookup of song lore (RAG) so the final
                              response is grounded in real song descriptions
                              rather than only numeric scores

The loop runs until Claude decides the results are good or the iteration cap
(MAX_ITERATIONS) is reached.  Every tool call is logged to the JSON-Lines
file so the full reasoning trace is auditable.

Usage
-----
    from src.agent import MusicRecommenderAgent
    agent = MusicRecommenderAgent("data/songs.csv")
    result = agent.run("I want something chill for late-night studying")
    print(result["response"])
"""

from __future__ import annotations

import json
import math
import time
from pathlib import Path
from typing import Any, Dict, List, Optional

import anthropic

from .guardrails import validate_preferences, validate_k
from .logger import get_logger
from .recommender import load_songs, recommend_songs
from .retriever import DEFAULT_LORE_DIR, SongLoreRetriever

logger = get_logger(__name__)

# ── Constants ────────────────────────────────────────────────────────────────

MAX_ITERATIONS = 12         # hard cap on agentic loop turns (worst case: 2 retries × 3 tools + parse + retrieve + respond ≈ 11)
MODEL = "claude-haiku-4-5-20251001"

# Quality thresholds used by evaluate_quality
_MIN_TOP_SCORE = 2.0        # below this → no strong match, needs refinement
_MAX_RETRIES = 2            # how many adjust→re-rank cycles before giving up

# Retrieval defaults
_DEFAULT_RETRIEVE_K = 3
_MAX_RETRIEVE_K = 10

# ── Tool schemas (passed to the API) ─────────────────────────────────────────

_TOOLS: List[Dict[str, Any]] = [
    {
        "name": "parse_preferences",
        "description": (
            "Parse a natural-language music request into a structured preferences "
            "dict.  Only include fields you can confidently infer from the request. "
            "Do not hallucinate values that were not implied by the user."
        ),
        "input_schema": {
            "type": "object",
            "properties": {
                "genre": {
                    "type": "string",
                    "description": (
                        "Music genre.  Must be one of: pop, lofi, rock, ambient, jazz, "
                        "synthwave, indie pop, classical, reggaeton, country, metal, "
                        "afrobeat, blues, house, folk.  Omit if not inferable."
                    ),
                },
                "mood": {
                    "type": "string",
                    "description": (
                        "Emotional mood.  Must be one of: happy, chill, intense, relaxed, "
                        "focused, moody, serene, fiery, nostalgic, rebellious, celebratory, "
                        "soulful, euphoric, tender, sad.  Omit if not inferable."
                    ),
                },
                "energy": {
                    "type": "number",
                    "description": "Intensity 0.0 (very calm) – 1.0 (very intense).  Omit if not inferable.",
                },
                "valence": {
                    "type": "number",
                    "description": "Positivity 0.0 (dark/sad) – 1.0 (bright/happy).  Omit if not inferable.",
                },
                "danceability": {
                    "type": "number",
                    "description": "How danceable 0.0–1.0.  Omit if not inferable.",
                },
                "acousticness": {
                    "type": "number",
                    "description": "Acoustic feel 0.0 (electronic) – 1.0 (fully acoustic).  Omit if not inferable.",
                },
                "tempo_bpm": {
                    "type": "number",
                    "description": "Target BPM 50–220.  Omit if not inferable.",
                },
            },
            "required": [],
        },
    },
    {
        "name": "rank_songs",
        "description": (
            "Score every song in the catalog against the given preferences and return "
            "the top-k results.  Call this after parse_preferences (or adjust_preferences)."
        ),
        "input_schema": {
            "type": "object",
            "properties": {
                "preferences": {
                    "type": "object",
                    "description": "Preference dict from parse_preferences or adjust_preferences.",
                },
                "k": {
                    "type": "integer",
                    "description": "How many results to return.  Default 5.",
                    "default": 5,
                },
            },
            "required": ["preferences"],
        },
    },
    {
        "name": "evaluate_quality",
        "description": (
            "Evaluate the quality of a recommendation list.  Returns a quality report "
            "that tells you whether the results are good enough to present or whether "
            "you should call adjust_preferences and re-rank."
        ),
        "input_schema": {
            "type": "object",
            "properties": {
                "recommendations": {
                    "type": "array",
                    "description": "The list of songs returned by rank_songs.",
                    "items": {"type": "object"},
                },
                "preferences": {
                    "type": "object",
                    "description": "The preferences that produced these recommendations.",
                },
            },
            "required": ["recommendations", "preferences"],
        },
    },
    {
        "name": "adjust_preferences",
        "description": (
            "Loosen or shift preferences to improve recommendation quality after "
            "evaluate_quality reports issues.  Returns a new preferences dict.  "
            "Use the 'issue' field from the quality report to guide the adjustment."
        ),
        "input_schema": {
            "type": "object",
            "properties": {
                "current_preferences": {
                    "type": "object",
                    "description": "The preferences dict to adjust.",
                },
                "strategy": {
                    "type": "string",
                    "enum": ["drop_genre", "drop_mood", "relax_numeric", "drop_all_categorical"],
                    "description": (
                        "drop_genre: remove the genre constraint to widen search.  "
                        "drop_mood: remove the mood constraint.  "
                        "relax_numeric: shift numeric targets 30%% toward neutral (0.5).  "
                        "drop_all_categorical: remove both genre and mood constraints."
                    ),
                },
            },
            "required": ["current_preferences", "strategy"],
        },
    },
    {
        "name": "retrieve_song_context",
        "description": (
            "Retrieve descriptive lore (vibe, instrumentation, listening context, "
            "lyrical theme) for specific songs from the TF-IDF knowledge base.  "
            "Call this AFTER evaluate_quality reports the results are good, with "
            "the song_ids of your top recommendations.  Use the returned passages "
            "to ground your final response in real song descriptions instead of "
            "raw scores.  This is the RAG step — the final answer MUST reference "
            "concrete details from these passages."
        ),
        "input_schema": {
            "type": "object",
            "properties": {
                "query": {
                    "type": "string",
                    "description": (
                        "The user's original request, optionally enriched with "
                        "parsed preference values (e.g. 'chill late-night study lofi'). "
                        "Used to rank lore passages by relevance."
                    ),
                },
                "song_ids": {
                    "type": "array",
                    "items": {"type": "integer"},
                    "description": (
                        "List of song IDs to retrieve lore for.  Pass the IDs of "
                        "your top recommendations from rank_songs (typically 3)."
                    ),
                },
                "top_k": {
                    "type": "integer",
                    "description": "Maximum number of lore passages to return.  Default 3.",
                    "default": _DEFAULT_RETRIEVE_K,
                },
            },
            "required": ["query", "song_ids"],
        },
    },
]


# ── Tool implementations (pure Python, no LLM calls) ─────────────────────────

def _exec_parse_preferences(args: Dict[str, Any], songs: List[Dict]) -> Dict[str, Any]:
    """Validate and return parsed prefs; guardrails clamp/drop invalid values."""
    cleaned, warning = validate_preferences(args)
    if warning:
        logger.debug("parse_preferences guardrail fired: %s", warning)
    return {"preferences": cleaned, "guardrail_notes": warning.messages}


def _exec_rank_songs(args: Dict[str, Any], songs: List[Dict]) -> List[Dict[str, Any]]:
    """Run the existing scoring engine and return serialisable results."""
    prefs = args.get("preferences", {})
    k = validate_k(args.get("k", 5))

    cleaned_prefs, _ = validate_preferences(prefs)
    results = recommend_songs(cleaned_prefs, songs, k=k)

    serialised = []
    for song, score, explanation in results:
        serialised.append(
            {
                "id": song["id"],
                "title": song["title"],
                "artist": song["artist"],
                "genre": song["genre"],
                "mood": song["mood"],
                "energy": song["energy"],
                "score": round(score, 3),
                "reasons": explanation,
            }
        )
    return serialised


def _exec_evaluate_quality(args: Dict[str, Any]) -> Dict[str, Any]:
    """
    Compute quality metrics and decide whether refinement is needed.

    Defensive against malformed input from the LLM.  In practice Claude
    sometimes passes a hand-reconstructed ``recommendations`` array with
    a field missing (e.g. forgets ``score`` or ``mood``); rather than
    crashing the whole agent loop on a ``KeyError`` we use ``.get()`` with
    safe defaults and surface "malformed_recs" as a quality issue.

    Metrics
    -------
    top_score       – score of the #1 result
    genre_diversity – fraction of unique genres in the list (0–1)
    mood_hit_rate   – fraction of results that match the target mood (if set)
    genre_hit_rate  – fraction of results that match the target genre (if set)
    issues          – list of human-readable problem descriptions
    needs_refinement – bool; True when the agent should call adjust_preferences
    """
    recs: List[Dict] = args.get("recommendations", [])
    prefs: Dict = args.get("preferences", {})
    issues: List[str] = []

    if not recs:
        return {
            "quality": "empty",
            "needs_refinement": True,
            "issues": ["no recommendations returned"],
            "top_score": 0,
            "genre_diversity": 0,
        }

    # Drop entries that aren't dicts; surface but don't crash on the rest.
    well_formed = [r for r in recs if isinstance(r, dict)]
    malformed_count = len(recs) - len(well_formed)
    if malformed_count:
        issues.append(
            f"{malformed_count} recommendation(s) skipped (not dict-shaped)"
        )
    if not well_formed:
        return {
            "quality": "empty",
            "needs_refinement": True,
            "issues": issues + ["no valid recommendations to evaluate"],
            "top_score": 0,
            "genre_diversity": 0,
        }

    # Note any per-record missing fields so the LLM and the log capture them,
    # but never raise.
    expected_fields = ("score", "genre", "mood")
    missing_field_count = sum(
        1 for r in well_formed
        for f in expected_fields if f not in r
    )
    if missing_field_count:
        issues.append(
            f"{missing_field_count} field(s) missing across recommendations "
            "— evaluation used safe defaults"
        )

    def _score_of(r: Dict) -> float:
        try:
            return float(r.get("score", 0.0))
        except (TypeError, ValueError):
            return 0.0

    scores = [_score_of(r) for r in well_formed]
    top_score = scores[0]

    # Score strength
    if top_score < _MIN_TOP_SCORE:
        issues.append(
            f"top score is {top_score:.2f} (threshold {_MIN_TOP_SCORE}) — "
            "no strong match in catalog"
        )

    # Genre diversity (Shannon entropy normalised to 0-1)
    genres = [r.get("genre", "_unknown") for r in well_formed]
    genre_counts: Dict[str, int] = {}
    for g in genres:
        genre_counts[g] = genre_counts.get(g, 0) + 1
    n = len(genres)
    entropy = -sum(
        (c / n) * math.log2(c / n) for c in genre_counts.values() if c > 0
    )
    max_entropy = math.log2(n) if n > 1 else 1.0
    genre_diversity = round(entropy / max_entropy, 3) if max_entropy > 0 else 0.0

    # Genre hit-rate
    genre_hit_rate = 0.0
    if prefs.get("genre"):
        hits = sum(
            1 for r in well_formed if r.get("genre") == prefs["genre"]
        )
        genre_hit_rate = round(hits / n, 2)
        if genre_hit_rate == 0:
            issues.append(
                f"none of the results matched target genre '{prefs['genre']}'"
            )

    # Mood hit-rate
    mood_hit_rate = 0.0
    if prefs.get("mood"):
        hits = sum(
            1 for r in well_formed if r.get("mood") == prefs["mood"]
        )
        mood_hit_rate = round(hits / n, 2)

    # Informational issues (missing/skipped data) should NOT force a retry —
    # the agent can still progress to the RAG step with safe-defaulted values.
    # Only score / genre / mood mismatches are actionable refinement triggers.
    _INFO_KEYWORDS = ("missing", "skipped")
    blocking_issues = [
        i for i in issues
        if not any(kw in i.lower() for kw in _INFO_KEYWORDS)
    ]
    needs_refinement = bool(blocking_issues)

    return {
        "quality": "good" if not blocking_issues else "needs_improvement",
        "needs_refinement": needs_refinement,
        "top_score": round(top_score, 3),
        "genre_diversity": genre_diversity,
        "genre_hit_rate": genre_hit_rate,
        "mood_hit_rate": mood_hit_rate,
        "result_count": n,
        "issues": issues,
        "summary": (
            f"top_score={top_score:.2f}, diversity={genre_diversity:.2f}, "
            f"genre_hit={genre_hit_rate:.0%}, mood_hit={mood_hit_rate:.0%}"
            + (f", issues: {'; '.join(issues)}" if issues else "")
        ),
    }


def _exec_adjust_preferences(args: Dict[str, Any]) -> Dict[str, Any]:
    """
    Apply a broadening strategy to the current preferences.
    Returns an updated prefs dict.
    """
    prefs = dict(args.get("current_preferences", {}))
    strategy: str = args.get("strategy", "drop_genre")

    original_keys = set(prefs.keys())

    if strategy == "drop_genre":
        prefs.pop("genre", None)

    elif strategy == "drop_mood":
        prefs.pop("mood", None)

    elif strategy == "drop_all_categorical":
        prefs.pop("genre", None)
        prefs.pop("mood", None)

    elif strategy == "relax_numeric":
        for field in ("energy", "valence", "danceability", "acousticness"):
            if field in prefs and prefs[field] is not None:
                val = float(prefs[field])
                # Move 30% toward neutral (0.5)
                prefs[field] = round(val + (0.5 - val) * 0.3, 3)

    dropped = original_keys - set(prefs.keys())
    logger.debug("adjust_preferences: strategy=%s dropped=%s", strategy, dropped)

    cleaned, _ = validate_preferences(prefs)
    return {"adjusted_preferences": cleaned, "strategy_applied": strategy}


def _exec_retrieve_song_context(
    args: Dict[str, Any],
    retriever: SongLoreRetriever,
) -> Dict[str, Any]:
    """
    RAG step: return lore passages for the requested song ids ranked by
    cosine similarity to the query.

    Validates inputs defensively so a malformed tool call never crashes the
    loop — bad input degrades to an empty-passages payload with a warning.
    """
    query = args.get("query", "")
    raw_song_ids = args.get("song_ids", [])
    raw_top_k = args.get("top_k", _DEFAULT_RETRIEVE_K)

    # Validate query
    if not isinstance(query, str) or not query.strip():
        return {
            "passages": [],
            "count": 0,
            "warning": "query must be a non-empty string",
        }

    # Validate song_ids
    if not isinstance(raw_song_ids, list):
        return {
            "passages": [],
            "count": 0,
            "warning": "song_ids must be a list of integers",
        }

    song_ids: List[int] = []
    bad_ids: List[Any] = []
    for sid in raw_song_ids:
        try:
            song_ids.append(int(sid))
        except (TypeError, ValueError):
            bad_ids.append(sid)

    if not song_ids:
        return {
            "passages": [],
            "count": 0,
            "warning": (
                "no valid integer song_ids supplied"
                + (f" (rejected: {bad_ids})" if bad_ids else "")
            ),
        }

    # Clamp top_k
    try:
        top_k = max(1, min(_MAX_RETRIEVE_K, int(raw_top_k)))
    except (TypeError, ValueError):
        top_k = _DEFAULT_RETRIEVE_K

    hits = retriever.retrieve(query, song_ids=song_ids, top_k=top_k)

    payload: Dict[str, Any] = {
        "passages": [h.to_dict() for h in hits],
        "count": len(hits),
    }
    if not hits:
        payload["warning"] = (
            "no lore retrieved — knowledge base may not cover these songs "
            "or the query had no overlapping vocabulary"
        )
    if bad_ids:
        payload["rejected_song_ids"] = bad_ids
    return payload


# ── Agent class ───────────────────────────────────────────────────────────────

class MusicRecommenderAgent:
    """
    Agentic music recommendation loop with RAG grounding.

    The agent:
      1. PLANS    – reads the user's request
      2. ACTS     – parses prefs, ranks songs
      3. CHECKS   – evaluates quality
      4. FIXES    – adjusts prefs and re-ranks if needed (up to _MAX_RETRIES times)
      5. GROUNDS  – retrieves song lore via TF-IDF (RAG)
      6. RESPONDS – returns a natural-language recommendation grounded in lore
    """

    def __init__(
        self,
        songs_path: str | Path,
        lore_dir: Optional[str | Path] = None,
    ) -> None:
        self.songs = load_songs(str(songs_path))
        self.retriever = SongLoreRetriever.from_directory(
            lore_dir if lore_dir is not None else DEFAULT_LORE_DIR
        )
        self._client = anthropic.Anthropic()
        logger.info(
            "MusicRecommenderAgent ready — catalog=%d lore=%d",
            len(self.songs),
            self.retriever.size,
        )

    # ── Public entry-point ───────────────────────────────────────────────────

    def run(self, user_request: str) -> Dict[str, Any]:
        """
        Process a free-text music request.

        Returns
        -------
        {
            "response":    str   – natural-language answer for the user
            "iterations":  int   – how many LLM turns were used
            "tool_calls":  list  – full trace of tool name / input / output
            "elapsed_s":   float – wall-clock seconds
        }
        """
        logger.info("agent_run_start | request=%r", user_request)
        t0 = time.perf_counter()

        messages = [{"role": "user", "content": user_request}]
        tool_trace: List[Dict[str, Any]] = []
        final_response: str = ""
        iteration = 0

        while iteration < MAX_ITERATIONS:
            iteration += 1
            logger.debug("agent_loop | iteration=%d", iteration)

            response = self._client.messages.create(
                model=MODEL,
                max_tokens=1024,
                system=self._system_prompt(),
                tools=_TOOLS,
                messages=messages,
            )

            # Separate text blocks from tool-use blocks
            text_parts = [b.text for b in response.content if b.type == "text"]
            tool_uses = [b for b in response.content if b.type == "tool_use"]

            # If Claude is done, collect its final answer
            if response.stop_reason == "end_turn" or not tool_uses:
                final_response = " ".join(text_parts).strip()
                logger.info(
                    "agent_loop | stop_reason=%s iteration=%d",
                    response.stop_reason, iteration,
                )
                break

            # Add assistant message to history
            messages.append({"role": "assistant", "content": response.content})

            # Execute each tool and collect results
            tool_results = []
            for tu in tool_uses:
                tool_output = self._dispatch(tu.name, tu.input)

                tool_trace.append(
                    {
                        "iteration": iteration,
                        "tool": tu.name,
                        "input": tu.input,
                        "output": tool_output,
                    }
                )
                logger.info(
                    "tool_call | tool=%s input_keys=%s",
                    tu.name,
                    list(tu.input.keys()),
                )

                tool_results.append(
                    {
                        "type": "tool_result",
                        "tool_use_id": tu.id,
                        "content": json.dumps(tool_output, ensure_ascii=False),
                    }
                )

            messages.append({"role": "user", "content": tool_results})

        elapsed = round(time.perf_counter() - t0, 2)
        logger.info(
            "agent_run_complete | iterations=%d elapsed_s=%.2f", iteration, elapsed
        )

        return {
            "response": final_response or "I wasn't able to generate recommendations.",
            "iterations": iteration,
            "tool_calls": tool_trace,
            "elapsed_s": elapsed,
        }

    # ── Tool dispatcher ──────────────────────────────────────────────────────

    def _dispatch(self, name: str, args: Dict[str, Any]) -> Any:
        if name == "parse_preferences":
            return _exec_parse_preferences(args, self.songs)
        if name == "rank_songs":
            return _exec_rank_songs(args, self.songs)
        if name == "evaluate_quality":
            return _exec_evaluate_quality(args)
        if name == "adjust_preferences":
            return _exec_adjust_preferences(args)
        if name == "retrieve_song_context":
            return _exec_retrieve_song_context(args, self.retriever)
        logger.warning("Unknown tool requested: %s", name)
        return {"error": f"unknown tool '{name}'"}

    # ── System prompt ────────────────────────────────────────────────────────

    def _system_prompt(self) -> str:
        genres = ", ".join(sorted({s["genre"] for s in self.songs}))
        moods = ", ".join(sorted({s["mood"] for s in self.songs}))
        catalog_size = len(self.songs)

        return f"""You are RhythmPulse, an agentic music recommendation assistant
with retrieval-augmented grounding.

CATALOG
  {catalog_size} songs   |   genres: {genres}
  moods: {moods}

BUDGET
  You have a strict cap of {MAX_ITERATIONS} loop iterations per request.
  Reaching Step 5 (retrieve lore) and Step 6 (respond) is REQUIRED.  Do not
  burn iterations chasing a perfect quality report — a "good enough" set of
  recommendations grounded in lore beats a perfect set without grounding.

YOUR WORKFLOW — follow this order every time:

  Step 1  PARSE  (call exactly ONCE)
    Call parse_preferences ONCE with the user's request.
    Only infer values the request clearly implies — leave fields you
    cannot confidently infer absent.  Empty preferences are fine; the
    recommender can still rank with partial information.  Do NOT call
    parse_preferences a second time, even if the first call returned
    few fields.

  Step 2  RANK
    Call rank_songs with the parsed preferences (k=5).

  Step 3  EVALUATE
    Call evaluate_quality with the rank_songs output.
    Read the "needs_refinement" field.

  Step 4  (conditional) ADJUST + RE-RANK
    If needs_refinement is true AND you have a clear, specific problem
    to fix, call adjust_preferences then rank_songs again.  Choose the
    strategy that addresses the reported issue:
      • genre missing from results  → drop_genre
      • mood missing from results   → drop_mood
      • low score AND genre present → drop_all_categorical
      • low score AND numeric heavy → relax_numeric
    You may retry AT MOST {_MAX_RETRIES} times, but STOP EARLIER if the
    next evaluation looks reasonable.  Reaching Step 5 matters more than
    a flawless quality report.  After {_MAX_RETRIES} retries, accept the
    current ranking and move on regardless of quality flags.

  Step 5  RETRIEVE LORE  (RAG — REQUIRED, never skip)
    Call retrieve_song_context with:
      – query: the user's original request, optionally enriched with the
               key preference words you parsed (e.g. "chill late-night
               studying lofi focused")
      – song_ids: the ids of your top 3 recommendations from the most
               recent rank_songs call
      – top_k: 3
    The returned passages describe each song's vibe, instrumentation,
    listening context, and lyrical theme.  You MUST use these passages
    to write the final response.

  Step 6  RESPOND
    Write a short, friendly response that:
      – names the top 3 recommendations with artist
      – for EACH song, references at least one concrete detail from its
        retrieved lore passage (instrumentation, vibe descriptor, listening
        context, or lyrical theme) — not just genre/mood labels
      – briefly explains why each fits the request
      – mentions if you had to broaden the search
    Keep tone warm and conversational.  Do NOT list raw scores.  Do NOT
    write a generic answer that ignores the retrieved passages.

RULES
  • Call parse_preferences exactly once.
  • Always call evaluate_quality before retrieving lore.
  • Always call retrieve_song_context before the final response — even if
    quality reports were imperfect.
  • Never skip straight to the final answer.
  • If the catalog has no good match, say so honestly in Step 6 (still
    after calling retrieve_song_context on whatever you got).
"""
