"""
RhythmPulse Agent – command-line runner.

Usage
-----
    python run_agent.py
    python run_agent.py "I want something chill for late-night studying"
    python run_agent.py --verbose "give me high energy workout music"

Options
-------
    --verbose   Print the full tool-call trace after the response.
    --help      Show this message.

Environment
-----------
Reads ANTHROPIC_API_KEY from a project-local ``.env`` file (loaded via
python-dotenv) or from the shell environment.  ``.env`` is gitignored.
"""

from __future__ import annotations

import sys
import json
import textwrap
from pathlib import Path

# ── Load .env BEFORE importing anthropic-using modules ────────────────────────
# python-dotenv is a hard dependency (see requirements.txt).  Loading here in
# the entry point keeps src/agent.py library-clean — anyone importing the
# agent from another script is responsible for setting up their own env.
from dotenv import load_dotenv

_PROJECT_ROOT = Path(__file__).resolve().parent
load_dotenv(_PROJECT_ROOT / ".env")

# Allow running from the project root without installing the package
sys.path.insert(0, str(_PROJECT_ROOT))

from src.agent import MusicRecommenderAgent  # noqa: E402  — must come after load_dotenv

DATA_PATH = _PROJECT_ROOT / "data" / "songs.csv"

DEMO_REQUESTS = [
    "I want something chill for late-night studying",
    "Give me high-energy workout music that really pumps me up",
    "I'm feeling nostalgic and want something acoustic and tender",
    "Something to dance to at a party — upbeat and electronic",
]


def _print_trace(tool_calls: list) -> None:
    print("\n" + "─" * 68)
    print("  AGENT TRACE")
    print("─" * 68)
    for i, tc in enumerate(tool_calls, 1):
        print(f"\n  [{i}] {tc['tool']}  (iteration {tc['iteration']})")
        print("      INPUT :", json.dumps(tc["input"], indent=10).replace("\n", "\n           "))
        out_preview = json.dumps(tc["output"])
        if len(out_preview) > 200:
            out_preview = out_preview[:200] + " …"
        print("      OUTPUT:", out_preview)
    print("─" * 68)


def main() -> None:
    args = sys.argv[1:]
    verbose = "--verbose" in args
    if verbose:
        args.remove("--verbose")
    if "--help" in args or "-h" in args:
        print(__doc__)
        return

    agent = MusicRecommenderAgent(DATA_PATH)

    if args:
        # Single request from command-line argument
        requests = [" ".join(args)]
    else:
        # Interactive demo loop
        print("\n🎵  RhythmPulse Agent\n")
        print("Type a music request (or press Enter to cycle through demos).\n")
        requests = None

    if requests:
        for req in requests:
            _run_one(agent, req, verbose)
        return

    # Interactive loop
    demo_idx = 0
    while True:
        try:
            user_input = input("You: ").strip()
        except (EOFError, KeyboardInterrupt):
            print("\nBye!")
            break

        if not user_input:
            req = DEMO_REQUESTS[demo_idx % len(DEMO_REQUESTS)]
            print(f"  (demo) {req}")
            demo_idx += 1
        else:
            req = user_input

        _run_one(agent, req, verbose)


def _run_one(agent: MusicRecommenderAgent, request: str, verbose: bool) -> None:
    print(f"\n{'═' * 68}")
    print(f"  Request : {request}")
    print(f"{'═' * 68}")

    result = agent.run(request)

    wrapped = textwrap.fill(result["response"], width=66,
                            initial_indent="  ", subsequent_indent="  ")
    print(f"\n{wrapped}\n")
    print(
        f"  ↳ {result['iterations']} iterations · "
        f"{len(result['tool_calls'])} tool calls · "
        f"{result['elapsed_s']}s"
    )

    if verbose:
        _print_trace(result["tool_calls"])


if __name__ == "__main__":
    main()
