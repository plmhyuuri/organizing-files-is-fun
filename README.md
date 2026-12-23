# organizing-files-is-fun

A local-first Python CLI that organizes files using keyword rules and an optional local classifier (TF-IDF + Logistic Regression). It reads only the beginning of supported documents, decides where each file should go, and moves only files with a clear decision.

Everything runs on your machine: extraction, classification, and model storage are local, and nothing extracted from your documents is transmitted anywhere. See [Local-first behavior](#local-first-behavior).

## Read this before running anything

- `orgfile` with no `--run` is a **preview only**. It does not move files, create folders, write history, create a lock file, or migrate legacy state. Use it to inspect what *would* happen.
- `orgfile --run` **actually moves files**. Files are taken from `--target` and sent to destination folders such as `~/Pictures`, `~/Videos`, `~/Audios`, `~/Archives`, or `~/Documents/<subfolder>`.
- `--target` is scanned **one level deep**. Files inside subdirectories of `--target` are never processed.
- The preview is a proposal, not a guarantee. Inspect the printed destination of every file before using `--run`.
- `--undo` only reverses moves recorded in the chosen history file. It does not undo unrelated file changes, and if a file's original path is now occupied it is restored under a unique name (e.g. `file_1.pdf`).
- Test with **copies of documents** in a temporary directory before using the tool on important folders.

## Quick Start

Run these commands from the project directory with the virtual environment activated (see [Installation](#installation)).

1. Install the package (plus optional PDF extraction if needed):

   ```bash
   python -m venv .venv
   source .venv/bin/activate
   pip install -e .
   # Optional: enable PDF text extraction
   pip install -e ".[pdf]"
   ```

2. Create a temporary test directory:

   ```bash
   mkdir -p ~/file-sorter-test
   ```

3. Put **copies** of a few sample documents in it:

   ```bash
   cp /path/to/copy/of/sample.pdf ~/file-sorter-test/
   cp /path/to/copy/of/sample.jpg ~/file-sorter-test/
   ```

4. Preview what would happen. No `--run`, so this is a dry-run:

   ```bash
   orgfile --target ~/file-sorter-test --history ~/file-sorter-test-history.json
   ```

5. Read the `[DRY RUN]`, `[REVIEW]`, and `[SKIP]` lines. Confirm that each proposed destination is correct.

6. Apply the same decisions:

   ```bash
   orgfile --run --target ~/file-sorter-test --history ~/file-sorter-test-history.json
   ```

7. If the result is wrong, undo the latest batch from that same history file:

   ```bash
   orgfile --undo --history ~/file-sorter-test-history.json
   ```

Use a dedicated history file for tests, as shown above. The default history file is shared by all targets, so mixing test runs with real runs can make `--undo` restore the wrong batch.

## Features

- **Extension, filename, and content based sorting**. Built-in extension rules handle everyday files; keyword rules and the optional classifier handle documents.
- **Two-stage document routing**: document-like files are first recognized as documents, then placed into a subfolder under `--documents-root`.
- **Dynamic categories**: training categories come from folder names, including nested folders such as `School/Geography`.
- **Local-first**: extraction, classification, and model storage happen on your machine. See [Local-first behavior](#local-first-behavior).
- **Preview by default**: use `--run` only after inspecting the preview.
- **Conservative decisions**: ambiguous or conflicting files are not auto-moved into a specific subject folder.
- **Undo support**: applied moves are recorded in a JSON history file.
- **Collision-safe moves**: an existing destination is never overwritten; a `_1`, `_2`, ... suffix is used instead.

## Supported formats

Text extraction supports: `.pdf`, `.docx`, `.txt`, `.md`, `.rtf`, `.csv`, `.xlsx`, `.pptx`.

PDF text extraction is optional and requires the `pdf` extra (`pip install -e ".[pdf]"`). Without it, `.pdf` files are still routed by extension/filename rules, but content extraction prints a warning and returns no text.

Extraction is intentionally bounded:

| Format | What is read |
|---|---|
| PDF | First 3 pages, up to the configured character limit |
| DOCX | Paragraphs and the first 2 tables, up to the configured character limit |
| TXT / MD / RTF | Beginning of the file |
| CSV | First rows |
| XLSX | First 2 sheets, up to 15 rows and 30 columns each |
| PPTX | Text from the first 6 slides, including table text |

Other file types are not content-extracted. They can still be routed by extension or filename rules; if nothing matches, they are left in place.

Scanned/image-only PDFs contain no extractable text. They are treated as documents but normally end up in `~/Documents/Others` rather than being guessed into a subject folder.

## Installation

**Requirements:** Python 3.11+ (required by the pinned scientific dependencies).

```bash
git clone https://github.com/plmhyuuri/organizing-files-is-fun.git
cd organizing-files-is-fun

python -m venv .venv
source .venv/bin/activate

pip install -e .
# Optional PDF extraction support:
pip install -e ".[pdf]"
```

This installs the `orgfile` command. You can also run `python -m organizing_files_is_fun` from the checkout; the old `python main.py` entry point remains as a compatibility wrapper.

For tests/development:

```bash
pip install -r requirements-dev.txt
pip install --no-deps -e .
```

### State location and legacy migration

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

## What `--target` means

`--target` is the directory whose **immediate files** are examined. It is not scanned recursively. Hidden files (names starting with `.`) and the tool's own internal files are skipped.

The same option is used for three different modes:

| Mode | How `--target` is used |
|---|---|
| Default preview / `--run` | Directory containing files to organize |
| `--train` | Directory containing already-sorted category folders used as training examples |
| `--evaluate` | Same training-directory layout as `--train` |

With the default CLI, files do **not** get moved into category subdirectories inside `--target`:

- `Pictures`, `Videos`, `Audios`, `Archives`, and `Documents` map to the corresponding folders in your home directory.
- Document subfolders such as `IELTS` or `School/Geography` map under `--documents-root` (default `~/Documents`).
- A custom label is placed in a subdirectory of `--target` only when documents-root routing is disabled, which is not the default CLI behavior.

Example:

Before:

```text
~/Downloads/
  IMG_1234.jpg
  DSAT practice.pdf
  notes.txt
  mystery.xyz
  Archive.zip
```

After a successful `--run` with `--target ~/Downloads`:

```text
~/Downloads/
  mystery.xyz                 # [SKIP]: left in place

~/Pictures/
  IMG_1234.jpg

~/Documents/
  SAT/
    DSAT practice.pdf
  Others/
    notes.txt                 # no confident document subfolder

~/Archives/
  Archive.zip
```

The exact document subfolder depends on your keyword rules and model. `notes.txt` shows the safe fallback: a document with no confident subfolder goes to `~/Documents/Others`.

If `--target` is omitted, the default is `~/Downloads`.

## How classification works

For each immediate file in `--target`, the organizer:

1. Extracts a bounded amount of text for supported formats.
2. Applies built-in extension rules and optional keyword rules from `--rules-file`.
3. Gets an ML prediction from a model, if one is available and the file format is supported.
4. Reconciles those signals into a decision.
5. For document-like files, runs a second pass to choose a subfolder under `--documents-root`.

The first pass produces an initial decision, usually a broad destination such as `Pictures`, `Videos`, `Audios`, `Archives`, or `Documents`. A specific user rule can name a document subfolder directly. The second pass decides or confirms the folder inside `Documents`, such as `IELTS`, `SAT`, `School/Geography`, or `Others`.

### Keyword rules

Rules are optional and stored in `~/.local/share/organizing_files_is_fun/rules.json` by default (or under `$XDG_DATA_HOME/organizing_files_is_fun/rules.json` when `XDG_DATA_HOME` is set).

Configure them interactively:

```bash
orgfile --setup-rules
```

Show the current rules:

```bash
orgfile --show-rules
```

Example rules file:

```json
{
  "SAT": ["sat", "collegeboard", "bluebook", "dsat"],
  "IELTS": ["ielts", "cambridge ielts", "band score"],
  "School/Geography": ["địa lý", "địa lí", "dia ly", "geography"]
}
```

Rule matching is deliberately conservative:

- Keywords match whole words or phrases, not arbitrary substrings. For example, `it` does not match inside `literature`.
- A keyword found in the filename outranks a keyword found in the file's content.
- Competing content-only matches are scored; ties are left undecided.
- A content-only rule that conflicts with the model prediction goes to `Others` instead of being guessed.

The built-in extension rules are the primary signal for images, videos, audio, and archives. They are not a claim about the content of the file.

### Outcomes and filesystem operations

A **decision** is the classification result. A **filesystem operation** is what the tool actually does after that decision. The console prefix describes the operation.

| Output | What it means | File moved? | Where the file ends up | Manual action needed? |
|---|---|---|---|---|
| `[DRY RUN]` | An auto decision was made, but `--run` was not used | No | Still in `--target`; the printed path is only a proposal | Inspect the proposal, then rerun with `--run` if correct |
| `[MOVED]` | An auto decision was applied successfully | Yes | Printed destination, with a `_1`/`_2` suffix if the name already existed | Only if the move was wrong: use `--undo` |
| `[REVIEW]` | Conflicting or ambiguous evidence, or a filename-only rule with no readable content; no confident auto decision | No | Still in `--target` | Yes: inspect the file, add/adjust rules, or move it manually |
| `[SKIP]` | No usable decision (fallback): unknown/unsupported extension, no name match, or an unreadable or low-confidence document. The file is left where it is. | No | Still in `--target` | Yes, if you care about that file |
| `[ERROR]` | A filesystem operation failed, such as an unreadable source or blocked destination | No for that file | Usually still in `--target` | Fix the cause and retry |
| `[WARN]` / `[INFO]` | Advisory message only | No | Unchanged | Read it; no action is required unless it points to a problem |

`[SKIP]` is **not** a move to a folder named `Others` or `_Review`. It means the file was left where it was.

### `Others`, `_Review`, and `_Unsorted`

These names have different roles:

| Name | Role |
|---|---|
| `Others` | A real destination folder under `--documents-root`, used when a document has no confident subfolder or when signals conflict |
| `_Review` | A reserved label excluded from training; blocked in keyword rules; never produced as a destination by the classifier |
| `_Unsorted` | A reserved label excluded from training; blocked in keyword rules; never produced as a destination by the classifier |

A document routed to `Documents` by extension or name rules can still land in `~/Documents/Others/` after the Documents second pass finds no confident subfolder. For example, a PDF with no extractable text is commonly reported as:

```text
[MOVED]   scan001.pdf -> ~/Documents/Others/scan001.pdf (doc:no extractable text -> Others)
```

## Training and evaluation

Training learns category names from folder names. It **only reads** your documents; it does not move, rename, or rewrite them. It writes a model file.

```bash
orgfile --train --target /path/to/sorted_docs
orgfile --evaluate --target /path/to/sorted_docs
```

### Which folders and files become training examples

Given this training directory:

```text
~/sorted-docs/
  IELTS/
    ielts-1.pdf             # training example, label "IELTS"
  SAT/
    sat-1.pdf               # training example, label "SAT"
  School/
    Geography/
      map.docx              # training example, label "School/Geography"
    History/
      essay.docx            # training example, label "School/History"
    syllabus.docx           # training example, label "School" (directly inside a top-level category folder)
  Obsidian Vault/
    mixed-notes.md          # NOT used: ignored folder
  Others/
    misc.pdf                # NOT used: reserved fallback folder
  loose.pdf                 # NOT used: file directly inside the training root
  Empty/
                            # NOT used: no supported files
```

Rules:

- Immediate subfolders of `--target` are candidate categories.
- One level of nested folders is supported, producing labels such as `School/Geography`.
- A folder becomes a category only if it **directly contains** at least one supported, non-hidden file.
- Empty folders and folders containing only unsupported files are ignored.
- Files directly inside the training root are ignored. Files directly inside a top-level category folder (such as `School/syllabus.docx`) are examples labeled with that folder (`School`).
- Hidden folders are ignored.
- `Others`, `_Review`, `_Unsorted`, and `Obsidian Vault` are excluded from training.
- Only supported file types (`.pdf`, `.docx`, `.txt`, `.md`, `.rtf`, `.csv`, `.xlsx`, `.pptx`) become examples.
- Exact duplicate `(label, text)` pairs are dropped. Exact duplicate text appearing under different labels is reported as a warning.

### Insufficient or imbalanced data

Training requires at least two non-empty category folders. Otherwise it prints an error and does not write a model.

Evaluation needs at least four examples and two categories, with at least two examples in every category. If there is less data, it prints a warning and skips metrics.

Warnings are printed when:

- any category has fewer than 5 examples;
- the largest category is more than three times the smallest;
- there are fewer than 20 total examples;
- duplicate content appears under different labels.

Calibration is only used when there are at least two classes, at least three examples per class, and at least 15 examples total. Otherwise evaluation uses an uncalibrated estimator and says so.

Good evaluation numbers do not guarantee good real-world results. Always preview on a representative sample.

### Model paths

| Situation | Model file used |
|---|---|
| Default `--model` | `~/.local/share/organizing_files_is_fun/model.joblib` |
| `--train`/`--evaluate` with `--target ~/Documents` and no explicit `--model` | `~/.local/share/organizing_files_is_fun/docs_model.joblib` |
| Organizer's document subfolder pass | `--docs-model`, default `~/.local/share/organizing_files_is_fun/docs_model.joblib` |

All state paths live under `$XDG_DATA_HOME/organizing_files_is_fun/` when `XDG_DATA_HOME` is set to an absolute path.

The organizer warns if the documents model looks stale compared with the `--documents-root` folders. Retrain after adding, removing, renaming, or moving category folders.

## Undo behavior and history

Real runs (`--run`) append one record per moved file to the history JSON. Each record includes a `batch_id` and timestamp. The batch ID is printed after a run.

```bash
# Undo only the latest pending batch (default)
orgfile --undo --history ~/.local/share/organizing_files_is_fun/history.json

# Undo all pending batches
orgfile --undo --all-batches --history ~/.local/share/organizing_files_is_fun/history.json

# Undo one specific batch
orgfile --undo --batch-id <batch_id> --history ~/.local/share/organizing_files_is_fun/history.json
```

| Command | What it restores | Other batches |
|---|---|---|
| `--undo` | Latest pending batch only | Remain pending |
| `--undo --all-batches` | Every pending batch | None remain if all succeed |
| `--undo --batch-id <id>` | Only the matching batch | Remain pending |

Undo limitations:

- It only reverses moves recorded in the chosen history file. It does not undo unrelated filesystem changes.
- New history records store absolute paths plus file identity metadata (and a SHA-256 digest for verified cross-filesystem copies).
- If a recorded destination was replaced, changed, or turned into a symlink, undo leaves that entry pending instead of moving the unrelated file. Legacy records without identity metadata are still restored on a best-effort basis when their paths are absolute.
- Legacy history records with relative paths are not restored automatically because their original working directory is unknown; they remain pending with a warning.
- If the original path is now occupied, undo reserves a unique suffixed name such as `file_1.pdf` atomically instead of overwriting.
- Unresolved entries remain in history and are reported as a partial undo.
- The history file must still exist and be readable. Invalid JSON is preserved under a unique `*.corrupt` backup; invalid individual entries may be preserved in a unique `*.invalid` sidecar. If a backup cannot be written, the operation stops before changing history.
- Undo does not remove destination folders that were created during `--run`.

Use the same `--history` path for the run and the undo. The default path is shared across all targets and batches.

## Local-first behavior

Verified against the application source:

- Text extraction happens locally in `organizing_files_is_fun/extractor.py`.
- Classification happens locally with scikit-learn/joblib in `organizing_files_is_fun/ml_classifier.py`.
- Model files are stored locally under `$XDG_DATA_HOME/organizing_files_is_fun/` (default `~/.local/share/organizing_files_is_fun/`).
- Extracted document text is not transmitted anywhere by the application.
- There are no telemetry calls or runtime HTTP/network requests in the application code.

The model file stores the fitted TF-IDF/logistic-regression parameters and metadata such as class names, sample count, training time, and a fingerprint of training paths/sizes/timestamps. It does not store your extracted document text.

Installing dependencies with `pip install -e .` (and optionally `-e ".[pdf]"`) or `pip install -r requirements-dev.txt` normally contacts a package index; that is the only expected network step.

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

## Important CLI options

| Option | Default | Purpose |
|---|---|---|
| `--version` | — | Print the installed version and exit |
| `--target` | `~/Downloads` | Directory to organize, train, or evaluate |
| `--run` | Off | Actually move files; without it, only preview |
| `--history` | `~/.local/share/organizing_files_is_fun/history.json` (XDG) | Undo log path |
| `--rules-file` | `~/.local/share/organizing_files_is_fun/rules.json` (XDG) | Keyword rules JSON path |
| `--model` | `~/.local/share/organizing_files_is_fun/model.joblib` (XDG) | Generic model path |
| `--documents-root` | `~/Documents` | Root folder for document subfolder destinations |
| `--docs-model` | `~/.local/share/organizing_files_is_fun/docs_model.joblib` (XDG) | Model for document subfolder classification |
| `--docs-max-chars` | `4000` | Maximum characters read from the start of a document for subfolder classification |
| `--setup-rules` | Off | Interactively edit keyword rules |
| `--show-rules` | Off | Print keyword rules and exit |
| `--train` | Off | Train a model from category folders under `--target` |
| `--evaluate` | Off | Report cross-validated metrics without retraining |
| `--undo` | Off | Restore moves from the history file |
| `--all-batches` | Off | With `--undo`, restore all pending batches |
| `--batch-id` | None | With `--undo`, restore only that batch |

Action flags (`--run`, `--undo`, `--train`, `--evaluate`, `--setup-rules`, `--show-rules`) are mutually exclusive. `--all-batches` and `--batch-id` require `--undo` and cannot be combined. `--docs-max-chars` must be a positive integer.

## Exit codes

- `0` — the command completed successfully, including a preview, an undo with nothing pending, a clean undo, or a recoverable corrupt history file that was safely backed up with a warning.
- `1` — the command could not complete safely or fully, such as legacy migration failure, unreadable rules or journal, a history read failure, failure to write a corrupt/invalid history backup, missing or unreadable target directory, failed training/evaluation, unknown `--batch-id`, or a partial undo. Diagnostics are printed with `[ERROR]` or `[WARN]`.
- `2` — invalid CLI usage (argparse), such as conflicting action flags, `--all-batches` without `--undo`, or non-positive `--docs-max-chars`.

Corrupt history JSON or invalid top-level history structure that can be preserved in a unique `*.corrupt` backup is treated as recoverable: the tool prints `[WARN]`, continues, and returns `0` if the rest of the command succeeds (an undo with no remaining entries prints `Nothing to undo.`). Invalid individual entries preserved in a unique `*.invalid` sidecar follow the same rule. If the history file cannot be read (for example, a permission error or a directory in place of the file) or a backup cannot be written, the command stops before changing history and returns `1`.

`orgfile`, `python -m organizing_files_is_fun`, and the compatibility `python main.py` entry point propagate the same exit codes.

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

## Troubleshooting

- **"Another organizer run appears to be active"**: wait for the other run to finish. Only remove `<target>/.file_sorter.lock` if you are sure no run is active.
- **"Cannot create category folder ..."**: a file exists with the same name as a needed category folder. Rename or move that file manually.
- **Model stale/fingerprint warning**: retrain with `--train` using the correct training directory.
- **No Documents subfolder model found**: rules still work; uncertain documents go to `~/Documents/Others`. Train with `orgfile --train --target ~/Documents`.
- **Many `[REVIEW]` or `[SKIP]` results**: add more representative examples, retrain, and/or improve keyword rules. Do not lower confidence thresholds just to force moves.
- **Undo restored to a `_1` name**: the original path was occupied, so undo used a unique name to avoid overwriting.

## Development

Project layout:

- `organizing_files_is_fun/main.py` — CLI flow, organization/undo orchestration, and journaled move transactions.
- `organizing_files_is_fun/paths.py` — XDG state paths and one-time legacy migration.
- `organizing_files_is_fun/fs_safety.py` — atomic writes, locking, reservations, identity checks, and verified copies.
- `organizing_files_is_fun/extractor.py` — bounded text extraction, with lazy optional PDF support.
- `organizing_files_is_fun/ml_classifier.py` — local training, evaluation, and prediction.
- `organizing_files_is_fun/rules.py` — keyword-rule validation, persistence, and matching.
- `organizing_files_is_fun/cli.py` — argument parser construction and option validation.
- Root `main.py`, `extractor.py`, `ml_classifier.py`, and `fs_safety.py` — compatibility wrappers aliasing the package modules.

Install development dependencies and the editable package:

```bash
pip install -r requirements-dev.txt
pip install --no-deps -e .
```

Run tests and byte-compile checks:

```bash
.venv/bin/python -m pytest -q -p no:cacheprovider
.venv/bin/python -m compileall -q organizing_files_is_fun tests
```

The test suite uses temporary directories and should not touch your real files. The CI workflow in `.github/workflows/ci.yml` runs the tests on supported Python versions and builds/smoke-tests the wheel. Release history is recorded in `CHANGELOG.md`.
