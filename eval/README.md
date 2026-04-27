# Evaluation Harness

This folder contains the **Reliability/Testing System** for RhythmPulse — the
piece that proves the AI works rather than just seeming to, and that
specifically verifies the RAG feature is integrated into the main loop.

## What it does

`run_eval.py` runs the full agent over a gold test set of natural-language
music requests, captures the agent's tool trace and final response for each,
and computes five per-case metrics plus an aggregate report.

A case **passes** only when:

1. The agent ran without raising.
2. It actually invoked `retrieve_song_context` (the RAG step).
3. All non-skipped checks pass (genre hit, mood hit, optional song-id hit,
   lore-grounding keyword check).

The retrieval-call check is the most important: if the agent skips RAG and
answers from priors, the case fails *even if the recommendation is good*.
This is what makes the RAG feature an integration test rather than a vibes
test.

## Files

| File              | Purpose |
|-------------------|---------|
| `test_cases.py`   | 12 `EvalCase` records covering core moods, genres, and an open-ended request. |
| `metrics.py`      | Pure-function metrics: trace inspection, hit-rate checks, lore-grounding keyword check, aggregation. |
| `run_eval.py`     | CLI entry point. Builds the agent, runs cases, writes a JSON report. |
| `results/`        | Timestamped JSON reports (gitignored except `.gitkeep`). |

## How to run

```bash
# Full suite (~12 cases, ~$0.30–$0.60 in Haiku 4.5 tokens, ~2.5 min wall-clock)
python -m eval.run_eval

# Cheap dev mode — first 3 cases
python -m eval.run_eval --limit 3

# Re-run a single case
python -m eval.run_eval --case chill_study

# CI / log-friendly (no color codes)
python -m eval.run_eval --no-color

# Pin output path (e.g. for the final submission report)
python -m eval.run_eval --out eval/results/submission.json
```

Exit codes: `0` if pass-rate ≥ 70%, `1` otherwise. Suitable for CI.

## Metrics

| Metric                | Definition |
|-----------------------|------------|
| `retrieval_called`    | `retrieve_song_context` appears in the tool trace. |
| `genre_hit`           | At least one top-3 song's genre is in `acceptable_genres`. |
| `mood_hit`            | At least one top-3 song's mood is in `acceptable_moods`. |
| `song_id_hit`         | (When set) at least one top-3 song id is in `acceptable_song_ids`. |
| `lore_grounded`       | Final response contains at least one phrase from `must_mention_any` (case-insensitive substring match). |
| `iterations`          | Number of LLM turns the agent used. |
| `tool_calls`          | Count of tool invocations in the trace. |
| `elapsed_s`           | Wall-clock seconds for one agent run. |

## Design choices

**Any-of acceptance for genre/mood.** Most queries have multiple valid
answers in this catalog (e.g., "chill study" legitimately accepts `lofi`
*and* `ambient`). Strict equality would punish reasonable alternatives and
penalise the agent for correct broadening behaviour.

**Keyword-based lore-grounding instead of LLM-as-judge.** The lore documents
were authored locally with deliberately distinctive vocabulary
("boom-bap", "drop-tuned", "Hammond organ", "lap steel", "dembow"). These
phrases are vanishingly unlikely to appear in a generic LLM answer about
the same query, so their presence is strong evidence that the retrieved
passages shaped the response. The trade-off is that this metric is a
proxy for grounding rather than a direct measure — if the agent reuses
non-distinctive phrases, the check might miss a genuine grounding case.
LLM-as-judge is listed as future work.

**One agent built, many cases.** The agent (and its retriever) is built
once at the start of the run and reused for every case, so the per-case
overhead is the API call only. `agent_ready_in <2s` confirms this.

**Errors don't abort the suite.** A case that crashes the agent is
recorded as a failed result and logged via the existing logger. Subsequent
cases still run.

## Reading the output

Per case the harness prints:

```
▶ chill_study   Lofi/ambient territory; classic study-vibe query.
  request: 'I want something chill for late-night studying'
  top-3: Library Rain [lofi/chill], Spacewalk Thoughts [ambient/chill], Midnight Coding [lofi/chill]
  ✓ retrieval  ✓ genre  ✓ mood  ✓ song_id  ✓ lore   →  PASS   (6 iters, 5 tool calls, 12.6s)
```

Then an aggregate block with pass-rate, retrieval-call rate (must be 100%
for the RAG feature to be considered integrated), genre/mood/lore hit
rates, and mean latency.

A timestamped JSON report is written to `eval/results/`. The report
contains every case's full response, top-3 picks, metrics breakdown, and
error string (if any) — suitable for paste-into-README evidence and for
diffing across runs.
