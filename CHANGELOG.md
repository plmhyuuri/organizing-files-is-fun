# Changelog

All notable changes to this project are documented here.

## [1.0.0] - 2026-12-24

### Added

- Installable `organizing_files_is_fun` package with an `orgfile` console entry point.
- `python -m organizing_files_is_fun` module entry point alongside the `main.py` compatibility wrapper.
- XDG state directory support (`$XDG_DATA_HOME/organizing_files_is_fun`, falling back to `~/.local/share/organizing_files_is_fun`).
- One-time, verified legacy state migration for history, rules, models, locks, journals, and backup sidecars without overwriting existing destinations or following symlinks.
- Optional `pdf` extra (`pymupdf>=2.2`) for PDF text extraction; PDF filename/extension routing remains available without it.
- Dedicated `rules.py` and `cli.py` package modules.
- CLI `--version`, mutually exclusive action validation, positive `--docs-max-chars` validation, and meaningful exit codes.
- Cross-filesystem move verification, recovery journaling, safe undo identity checks, and lock hardening from the Part 2 safety work.
- Expanded regression suite covering filesystem safety, XDG packaging/migration, CLI validation/exit codes, and malformed journal handling.
- GitHub Actions CI workflow for supported Python versions and wheel packaging.

### Changed

- Requires Python 3.11+ to match the declared dependency requirements.
- CLI preview remains the default; `--run` is required to move files, and dry-run never creates state, locks, or migration markers.
- `--all-batches` and `--batch-id` now require `--undo` and cannot be combined.
- Undo reports partial failures and never overwrites changed destination files.

### Fixed

- Missing optional PDF dependency now reports the correct install command.
- Malformed move journals fail closed with a clear error instead of crashing.
- Setup rules rejects unsafe category names before accepting keywords.
- Cross-filesystem promotion failures after the atomic replacement keep the recovery journal instead of clearing it and leaving an untracked duplicate.
- Malformed undo journals now require a valid `history_entry` and fail closed with the journal preserved.
- `--setup-rules` cancels cleanly on closed or non-interactive stdin instead of looping on the menu.
- Unreadable target directories report an error and exit cleanly without a traceback.
- `XDG_DATA_HOME` ignores tilde-prefixed values instead of expanding them, and NumPy is declared directly as a runtime dependency.
