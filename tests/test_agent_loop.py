"""
Integration test for the full agent loop with a MOCKED Anthropic client.

We don't hit the network here.  Instead we patch ``src.agent.anthropic.Anthropic``
to return a ``MagicMock`` whose ``messages.create`` is pre-loaded with a
sequence of canned responses that simulate Claude calling each tool in
turn and finally producing a text answer.

What this test proves
---------------------
* The 5-tool dispatcher routes ``parse_preferences``, ``rank_songs``,
  ``evaluate_quality``, ``retrieve_song_context`` correctly.
* The agent's message-history bookkeeping (assistant blocks → user
  tool_result blocks) does not raise on the new tool.
* ``agent.run()`` returns a populated ``response`` string, accurate
  ``iterations`` count, and a complete ``tool_calls`` trace.
* The agent terminates correctly on ``stop_reason='end_turn'``.
* The agent respects ``MAX_ITERATIONS`` if the LLM never says "done".

These are the regressions we'd want a CI run to catch *without* spending
money.
"""

from __future__ import annotations

from pathlib import Path
from typing import List
from unittest.mock import MagicMock, patch

import pytest

import src.agent as agent_module
from src.agent import MAX_ITERATIONS, MusicRecommenderAgent

DATA_PATH = Path(__file__).resolve().parent.parent / "data" / "songs.csv"


# ── Mock-block builders ──────────────────────────────────────────────────────


def _tool_use_block(name: str, args: dict, tool_id: str = "t1") -> MagicMock:
    block = MagicMock()
    block.type = "tool_use"
    block.name = name
    block.input = args
    block.id = tool_id
    # `text` attribute is checked via b.type, but MagicMock will happily
    # auto-create it; that's fine because the agent only reads b.text when
    # b.type == "text".
    return block


def _text_block(text: str) -> MagicMock:
    block = MagicMock()
    block.type = "text"
    block.text = text
    return block


def _response(content_blocks: List[MagicMock], stop_reason: str = "tool_use") -> MagicMock:
    response = MagicMock()
    response.content = content_blocks
    response.stop_reason = stop_reason
    return response


# ── Fixture: agent built with a mocked Anthropic client ──────────────────────


@pytest.fixture
def mocked_agent():
    """Build a real ``MusicRecommenderAgent`` whose Anthropic client is mocked.

    The retriever and song catalog are still real — we want to exercise the
    actual tool implementations, only the LLM side is faked.
    """
    fake_client = MagicMock()
    with patch.object(agent_module.anthropic, "Anthropic", return_value=fake_client):
        agent = MusicRecommenderAgent(DATA_PATH)
    # Hand back both so the test can program responses on the client.
    return agent, fake_client


# ── End-to-end happy path ────────────────────────────────────────────────────


class TestAgentLoopHappyPath:
    def test_full_five_tool_pipeline(self, mocked_agent):
        agent, fake_client = mocked_agent

        canned = [
            # Iteration 1: parse_preferences
            _response(
                [_tool_use_block(
                    "parse_preferences",
                    {"genre": "lofi", "mood": "chill"},
                    tool_id="t-parse",
                )],
                stop_reason="tool_use",
            ),
            # Iteration 2: rank_songs
            _response(
                [_tool_use_block(
                    "rank_songs",
                    {"preferences": {"genre": "lofi", "mood": "chill"}, "k": 5},
                    tool_id="t-rank",
                )],
                stop_reason="tool_use",
            ),
            # Iteration 3: evaluate_quality (will be evaluated with the real
            # rank_songs output captured in the previous iteration)
            _response(
                [_tool_use_block(
                    "evaluate_quality",
                    # Pass a synthetic-but-valid recommendations list so the
                    # real _exec_evaluate_quality returns a "good" report.
                    {
                        "preferences": {"genre": "lofi", "mood": "chill"},
                        "recommendations": [
                            {"id": 2, "title": "Midnight Coding", "genre": "lofi",
                             "mood": "chill", "score": 3.5},
                            {"id": 4, "title": "Library Rain",   "genre": "lofi",
                             "mood": "chill", "score": 3.4},
                            {"id": 9, "title": "Focus Flow",     "genre": "lofi",
                             "mood": "focused", "score": 3.3},
                        ],
                    },
                    tool_id="t-eval",
                )],
                stop_reason="tool_use",
            ),
            # Iteration 4: retrieve_song_context (the RAG step)
            _response(
                [_tool_use_block(
                    "retrieve_song_context",
                    {
                        "query": "chill lofi late-night studying",
                        "song_ids": [2, 4, 9],
                        "top_k": 3,
                    },
                    tool_id="t-retrieve",
                )],
                stop_reason="tool_use",
            ),
            # Iteration 5: final text answer
            _response(
                [_text_block(
                    "Here are three chill lofi picks: Midnight Coding, Library Rain, "
                    "and Focus Flow. Each leans on hushed instrumentals perfect for "
                    "late-night studying."
                )],
                stop_reason="end_turn",
            ),
        ]
        fake_client.messages.create.side_effect = canned

        result = agent.run("I want something chill for late-night studying")

        # Final response captured
        assert "Midnight Coding" in result["response"]
        assert "Library Rain" in result["response"]

        # Iterations counted correctly
        assert result["iterations"] == 5

        # Tool trace contains all four tool calls in order
        tool_names = [tc["tool"] for tc in result["tool_calls"]]
        assert tool_names == [
            "parse_preferences",
            "rank_songs",
            "evaluate_quality",
            "retrieve_song_context",
        ]

        # The retrieve step was actually exercised by the real retriever:
        retrieve_output = result["tool_calls"][-1]["output"]
        assert retrieve_output["count"] == 3
        assert {p["song_id"] for p in retrieve_output["passages"]} == {2, 4, 9}

        # The mock was called exactly once per iteration
        assert fake_client.messages.create.call_count == 5

    def test_agent_terminates_when_stop_reason_is_end_turn(self, mocked_agent):
        agent, fake_client = mocked_agent
        # First response is already a final answer with no tool calls.
        fake_client.messages.create.side_effect = [
            _response([_text_block("Direct answer.")], stop_reason="end_turn"),
        ]
        result = agent.run("hi")
        assert result["iterations"] == 1
        assert result["response"] == "Direct answer."
        assert result["tool_calls"] == []


# ── Edge cases ───────────────────────────────────────────────────────────────


class TestAgentLoopEdgeCases:
    def test_max_iterations_respected(self, mocked_agent):
        """If the LLM never says 'end_turn', the loop must bail out cleanly."""
        agent, fake_client = mocked_agent

        # Always reply with a parse_preferences tool call, never end_turn.
        def never_ending(*args, **kwargs):
            return _response(
                [_tool_use_block("parse_preferences", {}, tool_id="t-loop")],
                stop_reason="tool_use",
            )

        fake_client.messages.create.side_effect = never_ending

        result = agent.run("infinite test")
        # Loop should have stopped exactly at MAX_ITERATIONS.
        assert result["iterations"] == MAX_ITERATIONS
        # No final text was produced; agent returns the fallback message.
        assert "wasn't able to generate" in result["response"]
        # Trace recorded one tool call per iteration.
        assert len(result["tool_calls"]) == MAX_ITERATIONS

    def test_unknown_tool_returns_error_payload(self, mocked_agent):
        """An unrecognised tool name must not crash the loop."""
        agent, fake_client = mocked_agent

        fake_client.messages.create.side_effect = [
            _response(
                [_tool_use_block("nonexistent_tool", {"foo": "bar"})],
                stop_reason="tool_use",
            ),
            _response([_text_block("Recovered.")], stop_reason="end_turn"),
        ]
        result = agent.run("trigger unknown tool")
        # The dispatcher returned an error payload but the loop survived.
        assert result["tool_calls"][0]["tool"] == "nonexistent_tool"
        assert "error" in result["tool_calls"][0]["output"]
        assert result["response"] == "Recovered."


# ── Dispatcher routing (unit) ────────────────────────────────────────────────


class TestDispatcherRouting:
    def test_each_known_tool_routes(self, mocked_agent):
        agent, _ = mocked_agent

        # parse_preferences routes through validate_preferences
        out = agent._dispatch("parse_preferences", {"genre": "lofi"})
        assert out["preferences"] == {"genre": "lofi"}

        # rank_songs returns a list
        out = agent._dispatch("rank_songs", {"preferences": {"genre": "lofi"}, "k": 2})
        assert isinstance(out, list)

        # evaluate_quality returns a report dict
        out = agent._dispatch(
            "evaluate_quality",
            {"recommendations": [{"genre": "lofi", "mood": "chill", "score": 3.0}],
             "preferences": {"genre": "lofi"}},
        )
        assert "needs_refinement" in out

        # adjust_preferences returns adjusted_preferences key
        out = agent._dispatch(
            "adjust_preferences",
            {"current_preferences": {"genre": "pop"}, "strategy": "drop_genre"},
        )
        assert "genre" not in out["adjusted_preferences"]

        # retrieve_song_context returns passages key
        out = agent._dispatch(
            "retrieve_song_context",
            {"query": "chill lofi vinyl", "song_ids": [2, 4, 9], "top_k": 2},
        )
        assert "passages" in out
        assert isinstance(out["passages"], list)

    def test_unknown_tool_returns_error_dict(self, mocked_agent):
        agent, _ = mocked_agent
        out = agent._dispatch("does_not_exist", {})
        assert out == {"error": "unknown tool 'does_not_exist'"}
