"""
Structured logger for RhythmPulse.

Every module imports get_logger(__name__) and calls it like a normal logger.
Under the hood it writes:
  - Human-readable lines to stdout  (INFO+)
  - JSON-Lines to logs/recommendations.jsonl  (DEBUG+)

The JSON format is designed so each recommendation session can be replayed or
analysed offline.
"""

from __future__ import annotations

import json
import logging
import sys
import time
from pathlib import Path
from typing import Any

# ── Paths ────────────────────────────────────────────────────────────────────

LOGS_DIR = Path(__file__).resolve().parent.parent / "logs"
LOGS_DIR.mkdir(exist_ok=True)
LOG_FILE = LOGS_DIR / "recommendations.jsonl"

# ── JSON formatter ───────────────────────────────────────────────────────────

_SKIP_ATTRS = frozenset(
    {
        "name", "msg", "args", "levelname", "levelno", "pathname",
        "filename", "module", "exc_info", "exc_text", "stack_info",
        "lineno", "funcName", "created", "msecs", "relativeCreated",
        "thread", "threadName", "processName", "process", "message",
        "taskName",
    }
)


class _JSONFormatter(logging.Formatter):
    def format(self, record: logging.LogRecord) -> str:
        entry: dict[str, Any] = {
            "ts": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime(record.created)),
            "level": record.levelname,
            "logger": record.name,
            "msg": record.getMessage(),
        }
        # Attach any extra= fields passed by the caller
        for key, val in record.__dict__.items():
            if key not in _SKIP_ATTRS and not key.startswith("_"):
                try:
                    json.dumps(val)           # only include JSON-serialisable fields
                    entry[key] = val
                except (TypeError, ValueError):
                    entry[key] = repr(val)
        return json.dumps(entry, ensure_ascii=False)


# ── Factory ──────────────────────────────────────────────────────────────────

_configured_loggers: set[str] = set()


def get_logger(name: str) -> logging.Logger:
    """
    Return a logger for *name* with console + file handlers attached once.
    Subsequent calls for the same name return the already-configured logger.
    """
    log = logging.getLogger(name)

    if name in _configured_loggers:
        return log

    log.setLevel(logging.DEBUG)
    log.propagate = False           # avoid duplicate output if root is also configured

    # Console: INFO+, human-readable
    console_handler = logging.StreamHandler(sys.stdout)
    console_handler.setLevel(logging.INFO)
    console_handler.setFormatter(
        logging.Formatter("%(asctime)s [%(levelname)-8s] %(name)s — %(message)s",
                          datefmt="%H:%M:%S")
    )
    log.addHandler(console_handler)

    # File: DEBUG+, JSON Lines
    file_handler = logging.FileHandler(LOG_FILE, encoding="utf-8")
    file_handler.setLevel(logging.DEBUG)
    file_handler.setFormatter(_JSONFormatter())
    log.addHandler(file_handler)

    _configured_loggers.add(name)
    return log
