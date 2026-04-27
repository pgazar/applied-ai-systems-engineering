"""
Guardrails: validate and sanitize user preference inputs before they reach
the recommender or are returned from the LLM.  Every public function returns
a *clean* dict rather than raising, so the rest of the system never crashes on
bad input.  Warnings are emitted via the logger so every correction is
auditable.
"""

from __future__ import annotations

import logging
from typing import Any, Dict, List, Tuple

logger = logging.getLogger(__name__)

# ── Catalog constants ────────────────────────────────────────────────────────

VALID_GENRES: frozenset[str] = frozenset(
    {
        "pop", "lofi", "rock", "ambient", "jazz", "synthwave",
        "indie pop", "classical", "reggaeton", "country", "metal",
        "afrobeat", "blues", "house", "folk",
    }
)

VALID_MOODS: frozenset[str] = frozenset(
    {
        "happy", "chill", "intense", "relaxed", "focused",
        "moody", "serene", "fiery", "nostalgic", "rebellious",
        "celebratory", "soulful", "euphoric", "tender", "sad",
    }
)

_NUMERIC_FIELDS_0_1: Tuple[str, ...] = (
    "energy", "valence", "danceability", "acousticness"
)
_TEMPO_MIN, _TEMPO_MAX = 50, 220
_K_MIN, _K_MAX = 1, 50


# ── Public helpers ───────────────────────────────────────────────────────────

class GuardrailWarning:
    """Carries a list of corrections made during validation (non-fatal)."""

    def __init__(self, messages: List[str]) -> None:
        self.messages = messages

    def __bool__(self) -> bool:
        return bool(self.messages)

    def __str__(self) -> str:
        return "; ".join(self.messages)


def validate_preferences(
    prefs: Dict[str, Any],
    *,
    strict: bool = False,
) -> Tuple[Dict[str, Any], GuardrailWarning]:
    """
    Validate and sanitize a user-preferences dict.

    Returns
    -------
    (cleaned_prefs, warning)
        cleaned_prefs  – safe dict ready for the recommender
        warning        – GuardrailWarning with all corrections (empty if none)

    Raises
    ------
    ValueError
        Only when strict=True and at least one correction would have been made.
    """
    cleaned: Dict[str, Any] = {}
    notes: List[str] = []

    # ── Categorical ──────────────────────────────────────────────────────────

    if "genre" in prefs and prefs["genre"] is not None:
        g = str(prefs["genre"]).lower().strip()
        if g in VALID_GENRES:
            cleaned["genre"] = g
        else:
            notes.append(
                f"genre '{prefs['genre']}' is not in the catalog — constraint dropped"
            )
            # Do not include it: broadens search instead of crashing

    if "mood" in prefs and prefs["mood"] is not None:
        m = str(prefs["mood"]).lower().strip()
        if m in VALID_MOODS:
            cleaned["mood"] = m
        else:
            notes.append(
                f"mood '{prefs['mood']}' is not in the catalog — constraint dropped"
            )

    # ── Numeric 0-1 ──────────────────────────────────────────────────────────

    for field in _NUMERIC_FIELDS_0_1:
        raw = prefs.get(field)
        if raw is None:
            continue
        try:
            val = float(raw)
        except (TypeError, ValueError):
            notes.append(f"{field} value '{raw}' is not numeric — dropped")
            continue
        clamped = round(max(0.0, min(1.0, val)), 3)
        if abs(clamped - val) > 1e-9:
            notes.append(f"{field} clamped {val:.3f} → {clamped:.3f}")
        cleaned[field] = clamped

    # ── Tempo ────────────────────────────────────────────────────────────────

    if prefs.get("tempo_bpm") is not None:
        try:
            t = float(prefs["tempo_bpm"])
        except (TypeError, ValueError):
            notes.append(f"tempo_bpm '{prefs['tempo_bpm']}' is not numeric — dropped")
            t = None
        if t is not None:
            clamped_t = int(max(_TEMPO_MIN, min(_TEMPO_MAX, t)))
            if clamped_t != int(t):
                notes.append(f"tempo_bpm clamped {int(t)} → {clamped_t}")
            cleaned["tempo_bpm"] = clamped_t

    # ── Emit warnings ────────────────────────────────────────────────────────

    warning = GuardrailWarning(notes)
    for msg in notes:
        logger.warning("[guardrail] %s", msg)

    if strict and warning:
        raise ValueError(f"Preference validation failed: {warning}")

    return cleaned, warning


def validate_k(k: Any) -> int:
    """Return a safe top-k value, clamped to [1, 50]."""
    try:
        val = int(k)
    except (TypeError, ValueError):
        logger.warning("[guardrail] k='%s' is not an integer — defaulting to 5", k)
        return 5
    safe = max(_K_MIN, min(_K_MAX, val))
    if safe != val:
        logger.warning("[guardrail] k=%d out of range — clamped to %d", val, safe)
    return safe
