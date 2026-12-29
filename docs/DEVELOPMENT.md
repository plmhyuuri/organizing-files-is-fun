# Development

[Back to README](../README.md)

This guide covers the project layout, development setup, and test workflow.

Related: [Usage](USAGE.md) · [Training](TRAINING.md) · [Internals and safety](INTERNALS.md)

## Project layout

- `organizing_files_is_fun/main.py` — CLI flow, organization/undo orchestration, and journaled move transactions.
- `organizing_files_is_fun/paths.py` — XDG state paths and one-time legacy migration.
- `organizing_files_is_fun/fs_safety.py` — atomic writes, locking, reservations, identity checks, and verified copies.
- `organizing_files_is_fun/extractor.py` — bounded text extraction, with lazy optional PDF support.
- `organizing_files_is_fun/ml_classifier.py` — local training, evaluation, and prediction.
- `organizing_files_is_fun/rules.py` — keyword-rule validation, persistence, and matching.
- `organizing_files_is_fun/cli.py` — argument parser construction and option validation.
- Root `main.py`, `extractor.py`, `ml_classifier.py`, and `fs_safety.py` — compatibility wrappers aliasing the package modules.

## Setup

Install development dependencies and the editable package:

```bash
python -m venv .venv
source .venv/bin/activate
pip install -r requirements-dev.txt
pip install --no-deps -e .
```

## Tests

Run tests and byte-compile checks:

```bash
.venv/bin/python -m pytest -q -p no:cacheprovider
.venv/bin/python -m compileall -q organizing_files_is_fun tests
```

The test suite uses temporary directories and should not touch your real files. The CI workflow in `.github/workflows/ci.yml` runs the tests on supported Python versions and builds/smoke-tests the wheel. Release history is recorded in `CHANGELOG.md`.
