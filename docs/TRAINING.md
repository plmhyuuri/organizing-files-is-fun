# Supported formats and training

[Back to README](../README.md)

This guide covers what content the tool can read and how to train and evaluate a local model from your own folders.

Related: [Usage](USAGE.md) · [Internals and safety](INTERNALS.md) · [Development](DEVELOPMENT.md)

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

For how the model and rules combine into a decision, see [How classification works](INTERNALS.md#how-classification-works).
