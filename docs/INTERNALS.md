# Internals and safety

[Back to README](../README.md)

This document explains how the organizer makes decisions, verifies local-first behavior, stores state, and stays safe during filesystem operations.

Related: [Usage](USAGE.md) · [Training](TRAINING.md) · [Development](DEVELOPMENT.md)

## How classification works

For each immediate file in `--target`, the organizer:

1. Extracts a bounded amount of text for supported formats.
2. Applies built-in extension rules and optional keyword rules from `--rules-file`.
3. Gets an ML prediction from a model, if one is available and the file format is supported.
4. Reconciles those signals into a decision.
5. For document-like files, runs a second pass to choose a subfolder under `--documents-root`.

The first pass produces an initial decision, usually a broad destination such as `Pictures`, `Videos`, `Audios`, `Archives`, or `Documents`. A specific user rule can name a document subfolder directly. The second pass decides or confirms the folder inside `Documents`, such as `IELTS`, `SAT`, `School/Geography`, or `Others`.

Keyword-rule matching is conservative: whole words or phrases only, filename matches outrank content matches, competing content-only matches are scored with ties left undecided, and a content-only rule conflicting with the model prediction goes to `Others`. See [Keyword rules](USAGE.md#keyword-rules) for the user-facing behavior.

## Local-first behavior

Verified against the application source:

- Text extraction happens locally in `organizing_files_is_fun/extractor.py`.
- Classification happens locally with scikit-learn/joblib in `organizing_files_is_fun/ml_classifier.py`.
- Model files are stored locally under `$XDG_DATA_HOME/organizing_files_is_fun/` (default `~/.local/share/organizing_files_is_fun/`).
- Extracted document text is not transmitted anywhere by the application.
- There are no telemetry calls or runtime HTTP/network requests in the application code.

The model file stores the fitted TF-IDF/logistic-regression parameters and metadata such as class names, sample count, training time, and a fingerprint of training paths/sizes/timestamps. It does not store your extracted document text.

Installing dependencies with `pip install -e .` (and optionally `-e ".[pdf]"`) or `pip install -r requirements-dev.txt` normally contacts a package index; that is the only expected network step.

## State location and legacy migration

Application state is stored under the XDG data directory:

```text
${XDG_DATA_HOME:-~/.local/share}/organizing_files_is_fun/
  history.json
  rules.json
  model.joblib
  docs_model.joblib
  history.json.lock / history.json.journal.json   # shared undo lock and move journal
```

`XDG_DATA_HOME` must be an absolute path; empty, relative, or `~`-prefixed values fall back to `~/.local/share`.

Before the first non-preview command after upgrading, the old flat files directly under `~/.local/share/` (`file_sorter_history.json` plus its journal/lock/backups, `file_sorter_rules.json`, `file_sorter_model.joblib`, and `file_sorter_docs_model.joblib`) are migrated into that directory. Contents are verified, migrated state files use `0600` permissions, and legacy sources are removed only after the new copies are safely published. Existing destination files are never overwritten: both copies are preserved with a warning. Legacy symlinks are skipped without being followed. Dry-run preview does not perform migration or create state files. A successful migration is recorded in `.history.json.migration.json`; destination conflicts and skipped non-regular paths are recorded there too and are not retried automatically, so resolve them manually if needed.

## Command side effects

| Command | Filesystem changes | Config / model / history changes | Moves documents? |
|---|---|---|---|
| `--show-rules` | One-time legacy state migration may write XDG state | None to rules | No |
| Default preview (no `--run`) | None: no folders, lock file, history, or migration are created | None | No |
| `--run` | Creates destination folders; moves files; keeps `<target>/.file_sorter.lock`; one-time legacy migration | Appends move records to history; updates a short-lived move journal | **Yes** |
| `--train` | One-time legacy migration only; does not modify your documents | Writes or overwrites the model file | No |
| `--evaluate` | One-time legacy migration only | None to model/history | No |
| `--setup-rules` | One-time legacy migration only; does not modify your documents | Writes the rules file only if you choose "Save and exit" | No |
| `--undo` | Moves recorded files back; may create a missing parent folder for an original path; one-time legacy migration | Rewrites the history file with unresolved entries | **Yes** (restores) |

A per-target lock file, `<target>/.file_sorter.lock`, prevents concurrent **real runs** against the same target. A shared history lock (`<history>.lock`) also serializes real runs and `--undo` that use the same history file. Lock files are kept rather than deleted and are not created during dry-run.

On the first non-preview command after upgrading, legacy flat state under `~/.local/share/` is migrated into the XDG state directory before the command runs. Destination conflicts and non-regular legacy paths are reported as warnings, recorded in the migration marker, and are not retried automatically; resolve them manually if needed. Hard migration errors stop the command without removing the legacy source.

## Safety details and limitations

- Dry-run does not move files, create folders, write history, create a lock file, or migrate legacy state.
- Legacy state migration never overwrites existing destination files, never follows symlinks, verifies copied bytes, and removes legacy sources only after publication.
- Moves never overwrite an existing file; a unique suffix is used instead.
- Destination paths are reserved atomically, and rollback/cleanup only deletes files that still match the recorded reservation identity.
- Folder creation is refused if a file already exists where a category folder is needed.
- Symlinks inside the target and training dataset are skipped; text extraction refuses symlinks; undo refuses a symlink where the moved file should be.
- Lock creation does not follow symlinks and verifies the opened lock is a regular file.
- State files (history, rules, model, journal, backups) are written through securely created same-directory temporary files, restricted permissions, and atomic replacement.
- A lightweight journal records each move before filesystem changes. If a run is interrupted, the next real run or undo verifies and finishes or rolls back the operation; ambiguous states stop with the journal preserved.
- Cross-filesystem moves copy to a verified temporary file (size, stable source identity, and SHA-256 content match), promote atomically, and only then delete the source. Partial copies are cleaned up only when ownership is proven.
- Configured history, rules, model, lock, journal, and backup files are excluded from organization by canonical path, not only by extension.
- Only immediate files in `--target` are organized; subdirectories are not traversed.
- Filesystem identity/hash checks reduce risk but cannot eliminate the final race against a non-cooperating process modifying a file between verification and rename; legacy history records without identity metadata cannot be proven unmodified.
- Cross-filesystem copies preserve file mode and timestamps; ownership, ACLs, and extended attributes are not preserved.
- Journal recovery fails closed on unreadable/ambiguous state and requires manual inspection rather than guessing.
- Classification quality depends on your data. Small or imbalanced datasets can be unreliable.
- Keyword rules are heuristics. Tune them in the rules file (`--setup-rules`), not in application code.
- Cross-label duplicate detection is exact-content based, not semantic.
- Unsupported formats cannot be classified by content. They rely on extension/name rules or are left in place.
