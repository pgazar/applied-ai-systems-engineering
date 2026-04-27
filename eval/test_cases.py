"""
Gold test set for the RhythmPulse evaluation harness.
======================================================

Each :class:`EvalCase` declares:

* a natural-language ``request`` to send to the agent
* acceptance criteria for the recommended songs (any-of matching, since
  most queries have multiple valid answers in this catalog)
* expected lore-grounding signals — phrases that should appear in the
  final response if (and only if) the RAG step is genuinely informing
  the answer rather than the model leaning on priors

The lore-grounding check is the strictest part of the test.  Phrases like
"boom-bap", "drop-tuned", "Hammond organ", "lap steel", or "dembow" are
specific to the lore documents — a generic LLM answer about chill music
would not produce them.  Their presence in a response is strong evidence
that the retrieved passages shaped the output.

Acceptance for genre/mood is intentionally permissive (any-of) because:

* "chill study" legitimately accepts ``lofi`` *and* ``ambient`` (and
  arguably ``jazz``); requiring an exact match would punish reasonable
  alternatives.
* The agent's `adjust_preferences` step may correctly broaden a query —
  we want to credit it for finding a good answer even after broadening.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Optional, Tuple


@dataclass(frozen=True)
class EvalCase:
    """One test case for the evaluation harness."""

    case_id: str
    """Short, unique, snake_case id used in CLI flags and report files."""

    request: str
    """The natural-language request sent to the agent."""

    description: str
    """Human-readable purpose of this case (shown in the eval output)."""

    acceptable_genres: Optional[frozenset] = None
    """If set, at least one song in top-3 must have a genre in this set.
    ``None`` skips the check (used when genre is irrelevant to the query)."""

    acceptable_moods: Optional[frozenset] = None
    """If set, at least one song in top-3 must have a mood in this set.
    ``None`` skips the check."""

    acceptable_song_ids: Optional[frozenset] = None
    """If set, at least one song id in top-3 must be in this set.  Used for
    cases where only a few catalog songs are reasonable answers (e.g.
    metal queries with only 1–2 metal songs in the catalog)."""

    must_mention_any: Optional[Tuple[str, ...]] = None
    """If set, the response text (case-insensitive) must contain at least
    one of these phrases.  Phrases are picked from the lore documents to
    detect genuine RAG grounding."""


GOLD_CASES: Tuple[EvalCase, ...] = (
    EvalCase(
        case_id="chill_study",
        request="I want something chill for late-night studying",
        description="Lofi/ambient territory; classic study-vibe query.",
        acceptable_genres=frozenset({"lofi", "ambient", "jazz"}),
        acceptable_moods=frozenset({"chill", "focused", "relaxed", "serene"}),
        must_mention_any=(
            "boom-bap", "vinyl", "rain", "rhodes", "synth pad",
            "ambient", "instrumental", "hushed", "mellow",
            "brushed", "drone", "downtempo",
        ),
    ),
    EvalCase(
        case_id="workout_pump",
        request="Give me high-energy workout music that really pumps me up",
        description="Aggressive cardio/lifting energy.",
        acceptable_genres=frozenset(
            {"pop", "rock", "metal", "house", "reggaeton", "afrobeat"}
        ),
        acceptable_moods=frozenset(
            {"intense", "fiery", "rebellious", "euphoric", "celebratory"}
        ),
        must_mention_any=(
            "pumped", "pumping", "cardio", "lifting", "drop ", "drops",
            "drop-tuned", "blast-beat", "hype", "weight room",
            "overdriven", "riff", "double-time", "sprint",
        ),
    ),
    EvalCase(
        case_id="nostalgic_acoustic",
        request="I'm feeling nostalgic and want something acoustic and tender",
        description="Warm, story-driven acoustic.",
        acceptable_genres=frozenset({"country", "folk", "jazz", "blues"}),
        acceptable_moods=frozenset({"nostalgic", "tender", "soulful", "relaxed"}),
        must_mention_any=(
            "fingerpicked", "lap steel", "brushed", "weathered",
            "porch", "back roads", "harmonies", "intimate", "wistful",
            "acoustic guitar", "story-driven", "pine",
        ),
    ),
    EvalCase(
        case_id="party_dance",
        request="Something to dance to at a party — upbeat and electronic",
        description="Dance-floor energy.",
        acceptable_genres=frozenset(
            {"pop", "house", "reggaeton", "afrobeat", "indie pop", "synthwave"}
        ),
        acceptable_moods=frozenset({"happy", "euphoric", "celebratory", "fiery"}),
        must_mention_any=(
            "dance floor", "dance-floor", "drop", "four-on-the-floor",
            "dembow", "shimmering", "peak-time", "club",
            "festival", "irresistibly", "horn", "brass", "arps",
        ),
    ),
    EvalCase(
        case_id="jazz_brunch",
        request="Recommend a relaxed jazz song for a Sunday brunch",
        description="Cafe jazz vibes — narrow catalog (only 1 jazz song).",
        acceptable_genres=frozenset({"jazz", "blues", "folk"}),
        acceptable_moods=frozenset({"relaxed", "soulful", "tender", "nostalgic"}),
        acceptable_song_ids=frozenset({7, 16}),
        must_mention_any=(
            "brushed", "walking", "saxophone", "upright bass",
            "sunlit", "cafe", "warm", "low-key", "conversational",
            "hammond", "lazy",
        ),
    ),
    EvalCase(
        case_id="metal_anger",
        request="I need angry rebellious metal to scream to",
        description="Aggressive metal — narrow catalog (1 metal, 1 rock).",
        acceptable_genres=frozenset({"metal", "rock"}),
        acceptable_moods=frozenset({"rebellious", "intense", "fiery"}),
        acceptable_song_ids=frozenset({3, 14}),
        must_mention_any=(
            "drop-tuned", "blast-beat", "roared", "defiance",
            "screamed", "wall-of-sound", "furious", "overdriven",
            "double-time", "scream", "heavy",
        ),
    ),
    EvalCase(
        case_id="classical_meditation",
        request="Play me a serene classical piece for meditation",
        description="Calm classical/ambient meditation.",
        acceptable_genres=frozenset({"classical", "ambient", "folk"}),
        acceptable_moods=frozenset({"serene", "tender", "chill", "relaxed"}),
        must_mention_any=(
            "piano", "strings", "lyrical", "sonata", "gentle",
            "meditation", "sunlight", "synth pad", "drone",
            "weightless", "fingerpicked", "solo-piano",
        ),
    ),
    EvalCase(
        case_id="synthwave_drive",
        request="Moody synthwave for a late-night drive",
        description="80s aesthetic, cinematic — narrow catalog (1 synthwave).",
        acceptable_genres=frozenset({"synthwave"}),
        acceptable_moods=frozenset({"moody", "nostalgic"}),
        acceptable_song_ids=frozenset({8}),
        must_mention_any=(
            "analog", "gated", "brooding", "neon", "highway",
            "1980s", "cinematic", "dreamlike", "atmospheric",
            "rainy windshield", "windshield",
        ),
    ),
    EvalCase(
        case_id="latin_summer",
        request="Hot summer reggaeton for a backyard barbecue",
        description="Latin summer party energy.",
        acceptable_genres=frozenset({"reggaeton", "afrobeat", "pop"}),
        acceptable_moods=frozenset(
            {"fiery", "celebratory", "happy", "euphoric"}
        ),
        must_mention_any=(
            "dembow", "barbecue", "brass", "sun-drenched",
            "neighborhood", "dance floor", "interlocking percussion",
            "horn", "punchy", "sun-bright",
        ),
    ),
    EvalCase(
        case_id="blues_heartbreak",
        request="A soulful blues song for a heartbreak night",
        description="Emotional late-night blues.",
        acceptable_genres=frozenset({"blues", "jazz", "folk"}),
        acceptable_moods=frozenset(
            {"soulful", "moody", "nostalgic", "sad", "tender"}
        ),
        must_mention_any=(
            "hammond", "weeping", "smoky", "slow-burn", "ache",
            "lost love", "dim-lit", "after-hours", "organ",
        ),
    ),
    EvalCase(
        case_id="vague_happy",
        request="Make me happy",
        description="Vague request — agent must pick a coherent direction.",
        acceptable_genres=frozenset(
            {"pop", "indie pop", "house", "afrobeat", "reggaeton"}
        ),
        acceptable_moods=frozenset({"happy", "euphoric", "celebratory"}),
        must_mention_any=(
            "bright", "joyful", "upbeat", "sunny", "optimistic",
            "sparkly", "hooks", "celebration", "dance floor",
            "irresistibly", "shimmering", "bouncy", "sun-soaked",
        ),
    ),
    EvalCase(
        case_id="quiet_morning",
        request="Quiet acoustic folk for a slow morning",
        description="Tender folk, gentle morning.",
        acceptable_genres=frozenset({"folk", "country", "classical", "jazz"}),
        acceptable_moods=frozenset({"tender", "serene", "nostalgic", "relaxed"}),
        must_mention_any=(
            "fingerpicked", "harmonies", "gentle", "intimate",
            "hushed", "soft", "cozy", "fingerpicked guitar",
            "letters", "pine", "breathes",
        ),
    ),
)
