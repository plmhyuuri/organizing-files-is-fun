# Usage

[Back to README](../README.md)

This guide covers everyday use of `orgfile`: what gets organized, how to read the output, keyword rules, undo, CLI options, and troubleshooting.

Related: [Training](TRAINING.md) · [Internals and safety](INTERNALS.md) · [Development](DEVELOPMENT.md)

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

## Keyword rules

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

For supported formats and how much text is read, see [Supported formats](TRAINING.md#supported-formats).

## Outcomes and filesystem operations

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

## `Others`, `_Review`, and `_Unsorted`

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

XDG state paths live under `$XDG_DATA_HOME/organizing_files_is_fun/` when `XDG_DATA_HOME` is set to an absolute path. See [State location and legacy migration](INTERNALS.md#state-location-and-legacy-migration).

## Exit codes

- `0` — the command completed successfully, including a preview, an undo with nothing pending, a clean undo, or a recoverable corrupt history file that was safely backed up with a warning.
- `1` — the command could not complete safely or fully, such as legacy migration failure, unreadable rules or journal, a history read failure, failure to write a corrupt/invalid history backup, missing or unreadable target directory, failed training/evaluation, unknown `--batch-id`, or a partial undo. Diagnostics are printed with `[ERROR]` or `[WARN]`.
- `2` — invalid CLI usage (argparse), such as conflicting action flags, `--all-batches` without `--undo`, or non-positive `--docs-max-chars`.

Corrupt history JSON or invalid top-level history structure that can be preserved in a unique `*.corrupt` backup is treated as recoverable: the tool prints `[WARN]`, continues, and returns `0` if the rest of the command succeeds (an undo with no remaining entries prints `Nothing to undo.`). Invalid individual entries preserved in a unique `*.invalid` sidecar follow the same rule. If the history file cannot be read (for example, a permission error or a directory in place of the file) or a backup cannot be written, the command stops before changing history and returns `1`.

`orgfile`, `python -m organizing_files_is_fun`, and the compatibility `python main.py` entry point propagate the same exit codes.

## Troubleshooting

- **"Another organizer run appears to be active"**: wait for the other run to finish. Only remove `<target>/.file_sorter.lock` if you are sure no run is active.
- **"Cannot create category folder ..."**: a file exists with the same name as a needed category folder. Rename or move that file manually.
- **Model stale/fingerprint warning**: retrain with `--train` using the correct training directory.
- **No Documents subfolder model found**: rules still work; uncertain documents go to `~/Documents/Others`. Train with `orgfile --train --target ~/Documents`.
- **Many `[REVIEW]` or `[SKIP]` results**: add more representative examples, retrain, and/or improve keyword rules. Do not lower confidence thresholds just to force moves.
- **Undo restored to a `_1` name**: the original path was occupied, so undo used a unique name to avoid overwriting.
