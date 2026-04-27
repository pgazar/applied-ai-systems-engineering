"""
RhythmPulse evaluation harness — entry point.
=============================================

Runs the full agent over a gold test set and reports per-case + aggregate
metrics.  This is the rubric's required Reliability/Testing System: it
proves the AI works rather than just seeming to, and it specifically
verifies that the RAG step is integrated into the main loop (not a
side-car printed alongside).

Usage
-----
    # Full suite (12 cases, ~$0.30–$0.60 in Haiku 4.5 tokens, ~2.5 min)
    python -m eval.run_eval

    # Cheap dev mode — first N cases
    python -m eval.run_eval --limit 3

    # Re-run a single case by id
    python -m eval.run_eval --case chill_study

    # Disable color (logs / CI)
    python -m eval.run_eval --no-color

    # Override report output path
    python -m eval.run_eval --out eval/results/submission.json

Exit codes
----------
* ``0`` — pass-rate ≥ ``_PASS_THRESHOLD`` (default 70%).
* ``1`` — below threshold, or no cases ran.
* ``2`` — bad ``--case`` id.
"""

from __future__ import annotations

import argparse
import json
import sys
import time
from datetime import datetime, timezone
from pathlib import Path
from typing import List

from dotenv import load_dotenv

# Resolve project root and load .env BEFORE importing anthropic-using modules.
PROJECT_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(PROJECT_ROOT))
load_dotenv(PROJECT_ROOT / ".env")

from src.agent import MusicRecommenderAgent          # noqa: E402
from src.logger import get_logger                     # noqa: E402

from .metrics import (                                # noqa: E402
    CaseResult,
    aggregate,
    extract_top_k_from_trace,
    genre_hit,
    lore_grounded,
    mood_hit,
    retrieval_called,
    song_id_hit,
)
from .test_cases import GOLD_CASES, EvalCase          # noqa: E402

logger = get_logger(__name__)

DATA_PATH = PROJECT_ROOT / "data" / "songs.csv"
RESULTS_DIR = PROJECT_ROOT / "eval" / "results"
MODEL_NAME = "claude-haiku-4-5-20251001"

# Pass-rate threshold below which the run exits with code 1.
_PASS_THRESHOLD = 0.70


# ── Colored printing ─────────────────────────────────────────────────────────


class _Color:
    GREEN = "\033[32m"
    RED = "\033[31m"
    YELLOW = "\033[33m"
    BLUE = "\033[34m"
    BOLD = "\033[1m"
    DIM = "\033[2m"
    RESET = "\033[0m"

    @classmethod
    def disable(cls) -> None:
        for attr in ("GREEN", "RED", "YELLOW", "BLUE", "BOLD", "DIM", "RESET"):
            setattr(cls, attr, "")


# ── Per-case runner ──────────────────────────────────────────────────────────


def _run_one(agent: MusicRecommenderAgent, case: EvalCase) -> CaseResult:
    """Run a single case end-to-end, capturing any exception as an error.

    Errors are turned into failed-but-non-fatal results so one bad case
    does not abort the rest of the suite.
    """
    print(
        f"\n{_Color.BOLD}▶ {case.case_id}{_Color.RESET}  "
        f"{_Color.DIM}{case.description}{_Color.RESET}"
    )
    print(f"  request: {case.request!r}")

    try:
        agent_out = agent.run(case.request)
        response = agent_out.get("response", "")
        iterations = agent_out.get("iterations", 0)
        trace = agent_out.get("tool_calls", [])
        elapsed = float(agent_out.get("elapsed_s", 0.0))
        error = None
    except Exception as exc:  # noqa: BLE001  — we want all errors caught here
        logger.exception("agent crashed on case %s", case.case_id)
        return CaseResult(
            case_id=case.case_id,
            request=case.request,
            description=case.description,
            response="",
            iterations=0,
            tool_calls=0,
            elapsed_s=0.0,
            error=f"{type(exc).__name__}: {exc}",
            retrieval_called=False,
            genre_hit=False,
            mood_hit=False,
            song_id_hit=False,
            lore_grounded=False,
            top_k=[],
        )

    top_k = extract_top_k_from_trace(trace, k=3)

    result = CaseResult(
        case_id=case.case_id,
        request=case.request,
        description=case.description,
        response=response,
        iterations=iterations,
        tool_calls=len(trace),
        elapsed_s=elapsed,
        error=None,
        retrieval_called=retrieval_called(trace),
        genre_hit=genre_hit(top_k, case.acceptable_genres),
        mood_hit=mood_hit(top_k, case.acceptable_moods),
        song_id_hit=song_id_hit(top_k, case.acceptable_song_ids),
        lore_grounded=lore_grounded(response, case.must_mention_any),
        top_k=top_k,
    )

    _print_case_summary(result)
    return result


def _flag(label: str, ok: bool) -> str:
    icon = f"{_Color.GREEN}✓{_Color.RESET}" if ok else f"{_Color.RED}✗{_Color.RESET}"
    return f"{icon} {label}"


def _print_case_summary(r: CaseResult) -> None:
    if r.error:
        print(f"  {_Color.RED}ERROR:{_Color.RESET} {r.error}")
        return

    if r.top_k:
        title_line = ", ".join(
            f"{s.get('title', '?')} [{s.get('genre', '?')}/{s.get('mood', '?')}]"
            for s in r.top_k
        )
        print(f"  top-3: {title_line}")
    else:
        print(f"  {_Color.YELLOW}top-3: (no rank_songs in trace){_Color.RESET}")

    flags = "  ".join(
        [
            _flag("retrieval", r.retrieval_called),
            _flag("genre",     r.genre_hit),
            _flag("mood",      r.mood_hit),
            _flag("song_id",   r.song_id_hit),
            _flag("lore",      r.lore_grounded),
        ]
    )
    overall = (
        f"{_Color.GREEN}PASS{_Color.RESET}"
        if r.passed
        else f"{_Color.RED}FAIL{_Color.RESET}"
    )
    print(
        f"  {flags}   →  {overall}   "
        f"({r.iterations} iters, {r.tool_calls} tool calls, {r.elapsed_s}s)"
    )


# ── Aggregate printing ───────────────────────────────────────────────────────


def _print_aggregate(agg: dict) -> None:
    print(f"\n{_Color.BOLD}{'═' * 68}{_Color.RESET}")
    print(f"{_Color.BOLD}  AGGREGATE METRICS{_Color.RESET}")
    print(f"{_Color.BOLD}{'═' * 68}{_Color.RESET}")
    print(f"  case count:           {agg['case_count']}")
    print(
        f"  passed:               {agg['passed']} / {agg['case_count']}  "
        f"({agg['pass_rate']:.1%})"
    )
    print(f"  errors:               {agg['errors']}")
    print(
        f"  retrieval call rate:  {agg['retrieval_call_rate']:.1%}  "
        f"{_Color.DIM}(must be 100% for the RAG feature to be 'integrated'){_Color.RESET}"
    )
    print(f"  genre hit rate:       {agg['genre_hit_rate']:.1%}")
    print(f"  mood hit rate:        {agg['mood_hit_rate']:.1%}")
    print(f"  song-id hit rate:     {agg['song_id_hit_rate']:.1%}")
    print(f"  lore grounded rate:   {agg['lore_grounded_rate']:.1%}")
    print(f"  mean iterations:      {agg['mean_iterations']}")
    print(f"  mean tool calls:      {agg['mean_tool_calls']}")
    print(f"  mean latency:         {agg['mean_latency_s']}s")


# ── Persistence ──────────────────────────────────────────────────────────────


def _write_report(
    results: List[CaseResult],
    agg: dict,
    out_path: Path,
) -> None:
    out_path.parent.mkdir(parents=True, exist_ok=True)
    report = {
        "timestamp": datetime.now(timezone.utc).isoformat(timespec="seconds"),
        "model": MODEL_NAME,
        "pass_threshold": _PASS_THRESHOLD,
        "aggregate": agg,
        "cases": [r.to_dict() for r in results],
    }
    out_path.write_text(
        json.dumps(report, ensure_ascii=False, indent=2),
        encoding="utf-8",
    )


# ── CLI entry point ──────────────────────────────────────────────────────────


def _build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description="Run the RhythmPulse evaluation harness."
    )
    parser.add_argument(
        "--limit",
        type=int,
        default=None,
        help="Run only the first N cases (cheap dev mode).",
    )
    parser.add_argument(
        "--case",
        type=str,
        default=None,
        help="Run a single case by case_id.",
    )
    parser.add_argument(
        "--no-color",
        action="store_true",
        help="Disable ANSI color output.",
    )
    parser.add_argument(
        "--out",
        type=Path,
        default=None,
        help=(
            "Override output JSON path. "
            "Defaults to eval/results/eval_<timestamp>.json"
        ),
    )
    return parser


def main() -> int:
    args = _build_parser().parse_args()

    if args.no_color:
        _Color.disable()

    # Select cases
    if args.case:
        cases = [c for c in GOLD_CASES if c.case_id == args.case]
        if not cases:
            print(
                f"{_Color.RED}No case with id={args.case!r}.{_Color.RESET} "
                f"Known ids: {[c.case_id for c in GOLD_CASES]}"
            )
            return 2
    else:
        cases = list(GOLD_CASES)
        if args.limit is not None:
            cases = cases[: max(0, args.limit)]

    if not cases:
        print(f"{_Color.YELLOW}No cases selected.{_Color.RESET}")
        return 1

    print(
        f"{_Color.BOLD}RhythmPulse evaluation{_Color.RESET}  "
        f"({len(cases)} case{'s' if len(cases) != 1 else ''}, model={MODEL_NAME})"
    )

    # Build agent once
    t0 = time.perf_counter()
    agent = MusicRecommenderAgent(DATA_PATH)
    t_init = round(time.perf_counter() - t0, 2)
    print(f"  agent ready in {t_init}s")

    # Run cases
    results: List[CaseResult] = [_run_one(agent, c) for c in cases]

    # Aggregate + print + persist
    agg = aggregate(results)
    _print_aggregate(agg)

    if args.out:
        out_path = args.out
    else:
        ts = datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%SZ")
        suffix = f"_{args.case}" if args.case else (
            f"_limit{args.limit}" if args.limit else ""
        )
        out_path = RESULTS_DIR / f"eval_{ts}{suffix}.json"

    _write_report(results, agg, out_path)
    print(f"\n{_Color.DIM}report → {out_path}{_Color.RESET}")

    # Exit code
    if agg["pass_rate"] >= _PASS_THRESHOLD:
        print(
            f"{_Color.GREEN}{_Color.BOLD}OVERALL: PASS{_Color.RESET}  "
            f"(threshold {_PASS_THRESHOLD:.0%}, got {agg['pass_rate']:.1%})"
        )
        return 0
    print(
        f"{_Color.RED}{_Color.BOLD}OVERALL: FAIL{_Color.RESET}  "
        f"(threshold {_PASS_THRESHOLD:.0%}, got {agg['pass_rate']:.1%})"
    )
    return 1


if __name__ == "__main__":
    sys.exit(main())
