# Project rules

- Project: TabAgent / AutoML Agent with Experiment Memory (BE final year project).
- Use Python 3.12 on Windows; the project virtual environment is `.venv`.
- Never modify frozen Stage I artifacts under `results/`. Demo and test outputs
  must be written under `results/demo/` only.
- Do not change the behavior of `src/agent.py`, `src/data.py`, or
  `src/profiler.py`.
- New AutoPilot code belongs in `src/autopilot/`. Reuse existing helpers rather
  than creating a parallel implementation.
- `inspect_dataset` uses the target for its leakage screen. In modeling and
  evaluation, run it on the training split only, never on data that includes
  test rows.
- Before writing code, propose a plan and wait for approval.
- Add feature tests under `tests/`. Before finishing, run the full pytest suite:
  `python -m pytest -q`.
- Also run `python scripts/test_autopilot.py`,
  `python scripts/verify_autopilot.py`, and
  `python scripts/verify_data_engineering.py`.
- Verify all frozen SHA-256 checksums recorded in `README.md`.
- Stage files by name; never run `git add .`.
- Never commit or push unless explicitly asked.
