"""Command-line argument parser construction."""

from __future__ import annotations

import argparse
from pathlib import Path

from . import __version__, paths


def _positive_int(value: str) -> int:
    try:
        number = int(value)
    except ValueError as exc:
        raise argparse.ArgumentTypeError(f"expected a positive integer, got {value!r}") from exc
    if number <= 0:
        raise argparse.ArgumentTypeError(f"expected a positive integer, got {value!r}")
    return number


def build_parser(docs_max_chars_default: int) -> argparse.ArgumentParser:
    """Build the CLI parser with environment-aware default paths."""
    default_target = Path.home() / "Downloads"
    default_history = paths.default_history_file()
    default_model = paths.default_model_path()
    default_rules = paths.default_rules_file()
    default_documents_root = Path.home() / "Documents"
    default_docs_model = paths.default_docs_model_path()

    parser = argparse.ArgumentParser(
        description="Sort study files locally (preview by default; use --run to move)."
    )
    parser.add_argument(
        "--version",
        action="version",
        version=f"%(prog)s {__version__}",
    )
    actions = parser.add_mutually_exclusive_group()
    actions.add_argument(
        "--run",
        action="store_true",
        help="Actually move files (default is dry-run)",
    )
    actions.add_argument(
        "--undo",
        action="store_true",
        help="Undo the latest pending organization batch (use --all-batches to undo everything)",
    )
    actions.add_argument(
        "--train",
        action="store_true",
        help="Train the ML model from sorted category folders",
    )
    actions.add_argument(
        "--evaluate",
        action="store_true",
        help="Evaluate the dataset/model without retraining",
    )
    actions.add_argument(
        "--setup-rules",
        action="store_true",
        help="Interactively add/edit/remove keyword rules (saved to rules file)",
    )
    actions.add_argument(
        "--show-rules",
        action="store_true",
        help="Show configured keyword rules and exit",
    )
    parser.add_argument(
        "--all-batches",
        action="store_true",
        help="With --undo, restore all pending batches instead of only the latest",
    )
    parser.add_argument(
        "--batch-id",
        type=str,
        default=None,
        help="With --undo, restore only the specified batch id",
    )
    parser.add_argument(
        "--target",
        type=Path,
        default=default_target,
        help=f"Directory to organize (default: {default_target})",
    )
    parser.add_argument(
        "--model",
        type=Path,
        default=default_model,
        help=f"Model file path (default: {default_model})",
    )
    parser.add_argument(
        "--history",
        type=Path,
        default=default_history,
        help=f"Undo log path (default: {default_history})",
    )
    parser.add_argument(
        "--rules-file",
        type=Path,
        default=default_rules,
        help=f"Keyword rules JSON file (default: {default_rules})",
    )
    parser.add_argument(
        "--documents-root",
        type=Path,
        default=default_documents_root,
        help=f"Documents root for subfolder classification (default: {default_documents_root})",
    )
    parser.add_argument(
        "--docs-model",
        type=Path,
        default=default_docs_model,
        help=f"Model file for Documents subfolder classification (default: {default_docs_model})",
    )
    parser.add_argument(
        "--docs-max-chars",
        type=_positive_int,
        default=docs_max_chars_default,
        help=(
            "Max chars to read from document start for Documents subfolder "
            f"classification (default: {docs_max_chars_default})"
        ),
    )
    return parser
