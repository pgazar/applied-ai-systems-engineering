"""
Pytest configuration shared across all test modules.

* Ensures a dummy ``ANTHROPIC_API_KEY`` is set so the ``anthropic.Anthropic()``
  client can instantiate inside tests that don't reach the network.  Tests
  that exercise the agent loop must mock ``self._client.messages.create``
  themselves — the dummy key only prevents init from failing if a future
  SDK version starts validating at construction time.
* Adds the project root to ``sys.path`` so ``src.*`` and ``eval.*`` imports
  work regardless of how pytest is invoked.
"""

from __future__ import annotations

import os
import sys
from pathlib import Path

_PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(_PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(_PROJECT_ROOT))

# Set BEFORE any test module imports src.agent.
os.environ.setdefault("ANTHROPIC_API_KEY", "test-dummy-key-not-used")
