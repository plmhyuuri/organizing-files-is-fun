# organizing-files-is-fun

A local-first Python CLI that organizes files using keyword rules and an optional local classifier (TF-IDF + Logistic Regression). It reads only the beginning of supported documents, decides where each file should go, and moves only files with a clear decision.

Everything runs on your machine: extraction, classification, and model storage are local, and nothing extracted from your documents is transmitted anywhere. See [Local-first behavior](https://github.com/plmhyuuri/organizing-files-is-fun/blob/main/docs/INTERNALS.md#local-first-behavior).

## Read this before running anything

- `orgfile` with no `--run` is a **preview only**. It does not move files, create folders, write history, create a lock file, or migrate legacy state. Use it to inspect what *would* happen.
- `orgfile --run` **actually moves files**. Files are taken from `--target` and sent to destination folders such as `~/Pictures`, `~/Videos`, `~/Audios`, `~/Archives`, or `~/Documents/<subfolder>`.
- `--target` is scanned **one level deep**. Files inside subdirectories of `--target` are never processed.
- The preview is a proposal, not a guarantee. Inspect the printed destination of every file before using `--run`.
- `--undo` only reverses moves recorded in the chosen history file. It does not undo unrelated file changes, and if a file's original path is now occupied it is restored under a unique name (e.g. `file_1.pdf`).
- Test with **copies of documents** in a temporary directory before using the tool on important folders.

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

## Quick Start

After installing, try the tool on copies in a temporary directory:

1. Create a temporary test directory and copy a few sample documents into it:

   ```bash
   mkdir -p ~/file-sorter-test
   cp /path/to/copy/of/sample.pdf ~/file-sorter-test/
   cp /path/to/copy/of/sample.jpg ~/file-sorter-test/
   ```

2. Preview what would happen. No `--run`, so this is a dry-run:

   ```bash
   orgfile --target ~/file-sorter-test --history ~/file-sorter-test-history.json
   ```

3. Read the `[DRY RUN]`, `[REVIEW]`, and `[SKIP]` lines. Confirm that each proposed destination is correct. See [Outcomes](https://github.com/plmhyuuri/organizing-files-is-fun/blob/main/docs/USAGE.md#outcomes-and-filesystem-operations) for what each prefix means.

4. Apply the same decisions:

   ```bash
   orgfile --run --target ~/file-sorter-test --history ~/file-sorter-test-history.json
   ```

5. If the result is wrong, undo the latest batch from that same history file:

   ```bash
   orgfile --undo --history ~/file-sorter-test-history.json
   ```

Use a dedicated history file for tests, as shown above. The default history file is shared by all targets, so mixing test runs with real runs can make `--undo` restore the wrong batch.

## Practical example

With `--target ~/Downloads`, a real run moves immediate files to destinations like:

```text
Before (~/Downloads):                After a successful --run:
  IMG_1234.jpg                         ~/Pictures/IMG_1234.jpg
  DSAT practice.pdf                    ~/Documents/SAT/DSAT practice.pdf
  notes.txt                            ~/Documents/Others/notes.txt
  Archive.zip                          ~/Archives/Archive.zip
  mystery.xyz                          left in place [SKIP]
```

The exact document subfolder depends on your keyword rules and model. A document with no confident subfolder goes to `~/Documents/Others`; unsupported files with no matching rule are left in place. If `--target` is omitted, the default is `~/Downloads`.

Tune keyword rules interactively with `orgfile --setup-rules` (see [Keyword rules](https://github.com/plmhyuuri/organizing-files-is-fun/blob/main/docs/USAGE.md#keyword-rules)). Train a local model from your own category folders with `orgfile --train --target /path/to/sorted_docs` (see [Training and evaluation](https://github.com/plmhyuuri/organizing-files-is-fun/blob/main/docs/TRAINING.md#training-and-evaluation)).

## Common commands

| Command | What it does |
|---|---|
| `orgfile --target DIR` | Preview decisions without changing anything |
| `orgfile --run --target DIR` | Move files according to the preview |
| `orgfile --undo --history FILE` | Undo the latest pending batch |
| `orgfile --setup-rules` | Interactively edit keyword rules |
| `orgfile --show-rules` | Print the current keyword rules |
| `orgfile --train --target DIR` | Train a model from sorted category folders |
| `orgfile --evaluate --target DIR` | Report cross-validated metrics |
| `orgfile --version` | Print the installed version |

See [Important CLI options](https://github.com/plmhyuuri/organizing-files-is-fun/blob/main/docs/USAGE.md#important-cli-options) for defaults and all flags.

## Features

- **Extension, filename, and content based sorting**. Built-in extension rules handle everyday files; keyword rules and the optional classifier handle documents.
- **Two-stage document routing**: document-like files are first recognized as documents, then placed into a subfolder under `--documents-root`.
- **Dynamic categories**: training categories come from folder names, including nested folders such as `School/Geography`.
- **Local-first**: extraction, classification, and model storage happen on your machine. See [Local-first behavior](https://github.com/plmhyuuri/organizing-files-is-fun/blob/main/docs/INTERNALS.md#local-first-behavior).
- **Preview by default**: use `--run` only after inspecting the preview.
- **Conservative decisions**: ambiguous or conflicting files are not auto-moved into a specific subject folder.
- **Undo support**: applied moves are recorded in a JSON history file.
- **Collision-safe moves**: an existing destination is never overwritten; a `_1`, `_2`, ... suffix is used instead.

## Supported formats

Content extraction supports `.pdf`, `.docx`, `.txt`, `.md`, `.rtf`, `.csv`, `.xlsx`, and `.pptx` (PDF requires the optional `pdf` extra). Extraction is bounded: for example, PDFs read the first 3 pages, DOCX reads paragraphs and the first 2 tables, and XLSX reads the first 2 sheets (up to 15 rows and 30 columns each). Other files are still sorted by extension or filename rules, or left in place. Scanned/image-only PDFs are routed as documents but normally land in `~/Documents/Others`.

See [Supported formats](https://github.com/plmhyuuri/organizing-files-is-fun/blob/main/docs/TRAINING.md#supported-formats) for the full extraction limits.

## Documentation

| Guide | What it covers |
|---|---|
| [Usage](https://github.com/plmhyuuri/organizing-files-is-fun/blob/main/docs/USAGE.md) | `--target`, reading the output, keyword rules, undo and history, CLI options, exit codes, troubleshooting |
| [Training](https://github.com/plmhyuuri/organizing-files-is-fun/blob/main/docs/TRAINING.md) | Supported formats and extraction limits, training folder layout, evaluation, model paths |
| [Internals and safety](https://github.com/plmhyuuri/organizing-files-is-fun/blob/main/docs/INTERNALS.md) | Classification pipeline, local-first behavior, state layout and migration, locks, atomic moves, limitations |
| [Development](https://github.com/plmhyuuri/organizing-files-is-fun/blob/main/docs/DEVELOPMENT.md) | Project layout, dev setup, tests, CI |

## License

MIT — see [LICENSE](LICENSE).
