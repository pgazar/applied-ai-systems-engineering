# Dev / smoke-test scripts

These are not part of the deliverable — they're quick manual verification
scripts used during development. The canonical tests are:

  pytest                       # 103 deterministic offline tests
  python -m eval.run_eval      # 12-case live integration eval

Run a smoke test with:

  python scripts/smoke_retriever.py
  python scripts/smoke_agent_tool.py

