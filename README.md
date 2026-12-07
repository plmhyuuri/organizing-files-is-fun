# organizing-files-is-fun

A local-first Python CLI that organizes study/document files into category folders based on filename rules and an optional local ML classifier (TF-IDF + Logistic Regression).

It is designed to be safe: dry-run is the default, uncertain files are not auto-moved, and applied moves are recorded for undo.

## Features

- **Content + filename based sorting** (not just file extensions).
- **Dynamic categories**: training categories are discovered from subfolders in your training/target directory.
- **Local-first**: no cloud APIs, no external AI services.
- **Safe by default**: preview first (`dry-run`), then apply with `--run`.
- **Confidence-aware decisions**: files can be auto-moved, sent to review, or skipped/fallback.
- **Undo support**: applied moves are recorded in a JSON history file.
- **Collision-safe moves**: never overwrites existing files.

## Supported formats

Text extraction supports: `.pdf`, `.docx`, `.txt`, `.md`.

Other file types are skipped (reported as unsupported) so they are not misclassified.

## Installation

**Requirements:** Python 3.10+.

```bash
git clone https://github.com/<your-username>/organizing-files-is-fun.git
cd organizing-files-is-fun

python -m venv .venv
source .venv/bin/activate

pip install -r requirements.txt
```

For tests/development:

```bash
pip install -r requirements-dev.txt
```

## How categories work

Categories are **folder names**.

- For training (`--train`), the tool scans immediate subfolders of `--target` and treats each folder (except fallback/internal folders like `Others`, `_Review`, `_Unsorted`) as a category label.
- Files inside those category folders are used as training examples.
- To add a new category: create a new folder under the training directory and put representative documents inside it, then run `--train` again.
- Empty category folders are ignored during training.

The ML model does not hardcode category names; it learns from whatever category folders exist.

## Usage

Run commands from the project directory with the virtual environment activated.

```bash
# Preview (no filesystem changes)
python main.py --target /path/to/inbox

# Apply moves
python main.py --run --target /path/to/inbox

# Train model from already-sorted category folders
python main.py --train --target /path/to/sorted_docs

# Evaluate dataset/model behavior
python main.py --evaluate --target /path/to/sorted_docs --model ~/.local/share/file_sorter_model.joblib

# Undo latest pending batch
python main.py --undo --history ~/.local/share/file_sorter_history.json

# Undo all pending batches (older behavior)
python main.py --undo --all-batches --history ~/.local/share/file_sorter_history.json

# Undo a specific batch id
python main.py --undo --batch-id <batch_id> --history ~/.local/share/file_sorter_history.json
```

### Important CLI options

- `--target`: directory to organize/train/evaluate (default is configured in `main.py` as `TARGET_DIR`).
- `--model`: model path (default: `~/.local/share/file_sorter_model.joblib`).
- `--history`: undo history path (default: `~/.local/share/file_sorter_history.json`).

## Classification behavior

For each supported file, the organizer:

1. Extracts text (bounded by max chars).
2. Applies keyword rules (from `RULES` in `main.py`).
3. Gets an ML prediction (if a model exists).
4. Reconciles rule + ML into a final decision.

Decision outcomes:

- **`[DRY RUN]` / `[MOVED]` (auto)**: high-confidence decision; safe to move automatically.
- **`[REVIEW]`**: ambiguous/conflicting prediction; not moved automatically. Alternatives may be shown.
- **`[SKIP]`**: unsupported format, no extractable text, or low-confidence/unclassified result.

Safety notes:
- Files with no extractable text are not auto-classified as content matches.
- Filename-only rule matches with no extractable text are sent to review (not auto-moved).
- A confident rule/ML conflict is sent to review instead of guessing.

## Training and evaluation tips

- Use several real documents per category (more is better). Very small datasets produce unstable metrics.
- Keep categories balanced when possible.
- Avoid duplicate or near-duplicate files across categories (can leak label information).
- Retrain after adding/removing/changing category files:

```bash
python main.py --train --target /path/to/sorted_docs --model /path/to/model.joblib
```

`--evaluate` reports:
- accuracy / macro precision / recall / F1
- confusion matrix and per-class metrics
- misclassified examples (filenames)
- confidence distribution and simulated auto/review/fallback counts under default thresholds
- warnings for small/imbalanced data and cross-label duplicate content

Interpretation caution: good test results do not guarantee good real-world accuracy on your documents. Validate on a representative sample with `--dry-run` first.

## Undo behavior and history

- Real runs (`--run`) append move records to the undo history JSON.
- Each move record includes a `batch_id` (and timestamp) so runs can be undone safely.
- `--undo` restores the **latest pending batch** by default.
- Use `--all-batches` to restore all pending batches, or `--batch-id` for a specific batch.
- If some files cannot be restored (missing destination, occupied original path, permissions), unresolved entries remain in history for retry.
- Corrupt/invalid history is handled safely (corrupt JSON is backed up as `*.corrupt`; invalid entries may be preserved in `*.invalid` sidecar).

History is an append-only JSON log (no database).

## Safety guarantees / limitations

- Dry-run does not move files, create category folders, or write history.
- Organizer never overwrites existing files; name collisions get a unique suffix.
- Category-folder creation is refused if a conflicting file exists where a folder is needed.
- A per-target lock file prevents concurrent organizer runs in the same target directory (best-effort).
- Moves are recorded incrementally; if a batch fails mid-way, completed moves remain recoverable.

Limitations:
- Classification quality depends on your data. Small or imbalanced datasets can be unreliable.
- Cross-label duplicate detection is exact-content based (not semantic).
- Keyword rules are heuristics and may need tuning in `main.py`.
- Only immediate files in the target directory are organized (no recursive scan).

## Troubleshooting

- **"Another organizer run appears to be active"**: wait for the other run to finish, or remove stale lock only if you are sure no run is active (`.file_sorter.lock` in target dir).
- **"Cannot create category folder ..."**: a file exists with the same name as a category; rename/move that file manually.
- **Model stale/fingerprint warning**: retrain with `--train` using the correct training directory.
- **Many `[REVIEW]`/`[SKIP]` results**: add more labeled examples, retrain, and/or adjust rules/thresholds carefully.

## Development

Run tests:

```bash
.venv/bin/python -m pytest -q
```

The test suite uses temporary directories and should not touch your real files.
