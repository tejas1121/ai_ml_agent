# Project rules
- Project: TabAgent / AutoML Agent with Experiment Memory (BE final year project).
- Python 3.12 on Windows, venv in .venv. Tests: `python -m pytest -q` and
  `python scripts/test_autopilot.py`.
- FROZEN: never modify anything under results/ (Stage-1 results, verified by SHA-256
  checksums in README.md). Demo and test runs write to results/demo/ only.
- FROZEN v1 code: do not change the behaviour of src/agent.py, src/data.py or src/profiler.py.
- New AutoPilot code lives in src/autopilot/. Reuse existing helpers; never create a
  second parallel implementation.
- inspect_dataset uses the target for its leakage screen: in modeling and evaluation, run it
  on the training split only, never on data that includes test rows.
- Always propose a plan and wait for approval before writing code.
- Every feature needs pytest tests in tests/. Run the full suite before finishing, and
  verify the frozen checksums.
- Never use `git add .`; never commit or push unless I ask.
