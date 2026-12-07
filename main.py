"""CLI entry point for the local-first file organizer.

Flow: extract text -> combine keyword rules with the ML prediction -> move only
high-confidence results, present uncertain ones for review, and leave everything
else untouched. Every applied move is recorded so it can be undone safely.
"""

from __future__ import annotations

import argparse
import json
import os
import shutil
import uuid
from dataclasses import dataclass
from datetime import datetime, timezone
from pathlib import Path

from extractor import SUPPORTED_SUFFIXES, extract_text
from ml_classifier import (
    FALLBACK_CATEGORY,
    FALLBACK_DIRS,
    MODEL_PATH,
    evaluate_dataset,
    load_dataset,
    load_model,
    model_is_stale,
    predict_category,
    train_model,
)

TARGET_DIR = Path.home() / "test_organizer"
HISTORY_FILE = Path.home() / ".local/share/file_sorter_history.json"
LOCK_FILE = Path.home() / ".local/share/file_sorter.lock"

# Internal project files that must never be organized as user documents.
INTERNAL_NAMES = {".file_sorter.lock"}

# Deterministic rules. "Others" absorbs known non-categories such as VinFocus.
RULES: dict[str, list[str]] = {
    "SAT": ["sat ", "sat_", "collegeboard", "bluebook"],
    "IELTS": ["ielts", "reading passage 1"],
    "School": ["khối 10", "học kì", "chki", "ck1", "10a2"],
    "Others": ["vinfocus"],
}

RULE_CONFIDENCE = 0.90


@dataclass(frozen=True)
class Decision:
    """Final decision after reconciling rules and the ML prediction."""

    label: str
    status: str  # "auto" | "review" | "fallback"
    reason: str
    confidence: float
    alternatives: tuple[tuple[str, float], ...] = ()


_ACRONYM_BOUNDARY = __import__("re").compile(r"([A-Z]+)([A-Z][a-z])")


def normalize_name(text: str) -> str:
    """Normalize filename/content text for rule matching.

    Uses separator/camelCase/acronym splitting so ``SATMath.pdf`` and
    ``SAT_Math.pdf`` behave consistently. Keeps non-ASCII letters (e.g. Vietnamese).
    """
    from ml_classifier import _CAMEL_BOUNDARY, _NON_WORD

    # Split acronym boundaries first: "SATMath" -> "SAT Math"
    text = _ACRONYM_BOUNDARY.sub(r"\1 \2", text)
    text = _CAMEL_BOUNDARY.sub(r"\1 \2", text).lower()
    return " ".join(token for token in _NON_WORD.split(text) if token)


def match_rule(combined_text: str) -> tuple[str | None, str]:
    """Return the first matching rule category, or ``(None, "")``."""

    normalized = f" {normalize_name(combined_text)} "
    for folder_name, keywords in RULES.items():
        for keyword in keywords:
            needle = f" {normalize_name(keyword)} "
            if needle.strip() and needle.strip() in normalized:
                return folder_name, f"rule:{keyword.strip()}"
    return None, ""


def classify_file(
    filepath: Path,
    text: str,
    model_path: Path | None = None,
) -> Decision:
    """Reconcile keyword rules with the ML prediction.

    Rules still help, but they no longer *blindly* override the model: when the
    model is confident and disagrees, the file is sent to review rather than
    silently trusted to either side.
    """

    combined = f"{filepath.stem} {text}"
    rule_label, rule_reason = match_rule(combined)
    ml = predict_category(filepath, text, model_path=model_path)

    alts = tuple((lbl, score) for lbl, score in ml.alternatives if lbl not in FALLBACK_DIRS)

    if rule_label is not None:
        if ml.status == "auto" and ml.label == rule_label:
            return Decision(
                rule_label,
                "auto",
                f"rule+ml ({ml.confidence:.0%})",
                max(ml.confidence, RULE_CONFIDENCE),
                alts,
            )
        if ml.status == "auto" and ml.label != rule_label:
            return Decision(
                rule_label,
                "review",
                f"conflict: rule={rule_label}, ml={ml.label} ({ml.confidence:.0%})",
                ml.confidence,
                alts,
            )
        # The model is not confident enough to overrule the rule.
        if not (text or "").strip():
            return Decision(
                rule_label,
                "review",
                f"{rule_reason} (filename only; no extractable text)",
                RULE_CONFIDENCE,
                alts,
            )
        return Decision(rule_label, "auto", rule_reason, RULE_CONFIDENCE, alts)

    if ml.status in {"auto", "review"}:
        return Decision(ml.label, ml.status, f"ml ({ml.confidence:.0%})", ml.confidence, alts)

    # Distinguish empty/unreadable documents from low-confidence predictions.
    if not (text or "").strip():
        return Decision(FALLBACK_CATEGORY, "fallback", "no extractable text", ml.confidence, alts)
    return Decision(FALLBACK_CATEGORY, "fallback", "unclassified", ml.confidence, alts)


def get_unique_destination(dest_folder: Path, filename: str) -> Path:
    """Return a non-existing path in ``dest_folder``; never overwrites.

    Uses O_EXCL to claim a destination atomically so concurrent runs cannot pick
    the same target name.
    """
    dest_folder.mkdir(parents=True, exist_ok=True)
    dest_path = dest_folder / filename
    stem = dest_path.stem
    suffix = dest_path.suffix
    counter = 0
    while True:
        candidate = dest_path if counter == 0 else dest_folder / f"{stem}_{counter}{suffix}"
        try:
            fd = os.open(str(candidate), os.O_CREAT | os.O_EXCL | os.O_WRONLY)
        except FileExistsError:
            counter += 1
            continue
        except OSError:
            if not candidate.exists():
                return candidate
            counter += 1
            continue
        else:
            os.close(fd)
            try:
                os.unlink(candidate)
            except OSError:
                return candidate
            return candidate


def reserve_destination(dest_folder: Path, filename: str) -> Path:
    """Atomically reserve a destination path by creating a placeholder file.

    The caller is responsible for replacing/moving the real file into place.
    """
    dest_folder.mkdir(parents=True, exist_ok=True)
    dest_path = dest_folder / filename
    stem = dest_path.stem
    suffix = dest_path.suffix
    counter = 0
    while True:
        candidate = dest_path if counter == 0 else dest_folder / f"{stem}_{counter}{suffix}"
        try:
            fd = os.open(str(candidate), os.O_CREAT | os.O_EXCL | os.O_WRONLY)
        except FileExistsError:
            counter += 1
            continue
        os.close(fd)
        return candidate


def _release_reserved(path: Path) -> None:
    try:
        if path.exists() and path.is_file() and path.stat().st_size == 0:
            path.unlink()
    except OSError:
        pass


def _acquire_lock(lock_file: Path) -> int:
    lock_file.parent.mkdir(parents=True, exist_ok=True)
    fd = os.open(str(lock_file), os.O_CREAT | os.O_RDWR)
    try:
        import fcntl

        fcntl.flock(fd, fcntl.LOCK_EX | fcntl.LOCK_NB)
    except Exception:
        os.close(fd)
        raise
    try:
        os.ftruncate(fd, 0)
        os.write(fd, str(os.getpid()).encode("utf-8"))
    except OSError:
        pass
    return fd


def _release_lock(fd: int, lock_file: Path) -> None:
    try:
        import fcntl

        fcntl.flock(fd, fcntl.LOCK_UN)
    except Exception:
        pass
    try:
        os.close(fd)
    except OSError:
        pass


def _write_history(history_file: Path, moves: list[dict[str, str]]) -> None:
    """Atomically persist the move log so a crash cannot leave it half-written."""
    history_file.parent.mkdir(parents=True, exist_ok=True)
    tmp_file = history_file.with_suffix(history_file.suffix + ".tmp")
    tmp_file.write_text(
        json.dumps(moves, indent=2, ensure_ascii=False), encoding="utf-8"
    )
    os.replace(tmp_file, history_file)


def _normalize_history_entries(raw_entries: list[dict[str, str]]) -> list[dict[str, str]]:
    """Ensure every valid entry has a batch_id (migration for legacy format)."""
    normalized: list[dict[str, str]] = []
    for entry in raw_entries:
        item = {"src": entry["src"], "dst": entry["dst"]}
        batch_id = entry.get("batch_id")
        if isinstance(batch_id, str) and batch_id.strip():
            item["batch_id"] = batch_id
        else:
            item["batch_id"] = "legacy"
        ts = entry.get("timestamp")
        if isinstance(ts, str) and ts:
            item["timestamp"] = ts
        normalized.append(item)
    return normalized


class HistoryReadError(RuntimeError):
    pass


def _read_history_entries(history_file: Path) -> tuple[list[dict[str, str]], list[dict[str, str]]]:
    """Return (valid_entries, invalid_entries). Never raises for bad JSON."""
    try:
        raw = history_file.read_text(encoding="utf-8")
    except OSError as exc:
        raise HistoryReadError(f"Could not read undo log: {exc}") from exc
    try:
        data = json.loads(raw)
    except json.JSONDecodeError as exc:
        backup = history_file.with_suffix(history_file.suffix + ".corrupt")
        try:
            os.replace(history_file, backup)
            print(f"[WARN] Undo log was invalid JSON ({exc}). Saved as {backup.name}.")
        except OSError:
            print(f"[WARN] Undo log was invalid JSON ({exc}).")
        return [], []

    if not isinstance(data, list):
        backup = history_file.with_suffix(history_file.suffix + ".corrupt")
        try:
            os.replace(history_file, backup)
            print(f"[WARN] Undo log had invalid format. Saved as {backup.name}.")
        except OSError:
            print("[WARN] Undo log had invalid format.")
        return [], []

    valid: list[dict[str, str]] = []
    invalid: list[dict[str, str]] = []
    for entry in data:
        if (
            isinstance(entry, dict)
            and isinstance(entry.get("src"), str)
            and isinstance(entry.get("dst"), str)
            and entry["src"].strip()
            and entry["dst"].strip()
        ):
            item = {"src": entry["src"], "dst": entry["dst"]}
            if isinstance(entry.get("batch_id"), str) and entry["batch_id"].strip():
                item["batch_id"] = entry["batch_id"]
            if isinstance(entry.get("timestamp"), str) and entry["timestamp"].strip():
                item["timestamp"] = entry["timestamp"]
            valid.append(item)
        else:
            invalid.append(entry if isinstance(entry, dict) else {"_invalid": entry})
    if invalid:
        print(f"[WARN] Skipping {len(invalid)} invalid undo entr{'y' if len(invalid)==1 else 'ies'}.")
    return valid, invalid


def _is_internal_file(item: Path, target_dir: Path, history_file: Path, model_path: Path | None) -> bool:
    name = item.name
    if name in INTERNAL_NAMES:
        return True
    resolved = item.resolve()
    for internal in (history_file, model_path):
        if internal is None:
            continue
        try:
            if resolved == Path(internal).resolve():
                return True
        except OSError:
            continue
    # Also protect lock file placed in target dir.
    try:
        if resolved == (target_dir / ".file_sorter.lock").resolve():
            return True
    except OSError:
        pass
    return False


def _ensure_category_dir(target_dir: Path, label: str) -> Path:
    """Create/use a category directory safely.

    Refuses to use a path that exists but is not a directory (e.g. a file named
    'SAT'). Never deletes or relocates the conflicting file.
    """
    dest_folder = target_dir / label
    if dest_folder.exists() and not dest_folder.is_dir():
        raise FileExistsError(
            f"Cannot create category folder '{label}' because a file with that name exists."
        )
    dest_folder.mkdir(exist_ok=False if False else True)
    if not dest_folder.is_dir():
        raise FileExistsError(f"Category path is not a directory: {dest_folder}")
    return dest_folder


def organize(
    dry_run: bool = True,
    target_dir: Path | None = None,
    history_file: Path | None = None,
    model_path: Path | None = None,
) -> list[dict[str, str]]:
    """Organize files in ``target_dir``; returns the list of applied moves."""

    target_dir = Path(target_dir) if target_dir is not None else TARGET_DIR
    history_file = Path(history_file) if history_file is not None else HISTORY_FILE
    model_path = Path(model_path) if model_path is not None else MODEL_PATH
    lock_file = target_dir / ".file_sorter.lock"

    if not target_dir.is_dir():
        print(f"[ERROR] Target directory does not exist: {target_dir}")
        return []

    # Do not create lock files during dry-run.
    lock_fd = None
    if not dry_run:
        try:
            lock_fd = _acquire_lock(lock_file)
        except BlockingIOError:
            print("[ERROR] Another organizer run appears to be active for this directory. Try again later.")
            return []
        except OSError as exc:
            print(f"[ERROR] Could not acquire organizer lock: {exc}")
            return []

    try:
        if model_is_stale(target_dir, model_path):
            bundle = load_model(model_path)
            if bundle is None:
                print(
                    "[WARN] No model found. Run --train to improve"
                    " classification; keyword rules still apply."
                )
            elif not bundle.metadata.fingerprint:
                print(
                    "[WARN] Legacy model without dataset fingerprint loaded."
                    " It will be used, but run --train to refresh metadata and staleness checks."
                )
            else:
                print(
                    "[WARN] Model fingerprint does not match this target's category folders."
                    " If this directory is your training set, run --train. Using the existing model for now."
                )

        moves: list[dict[str, str]] = []
        existing_history, invalid_history = ([], [])
        batch_id = datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%SZ") + "-" + uuid.uuid4().hex[:8]
        batch_timestamp = datetime.now(timezone.utc).isoformat(timespec="seconds")
        if not dry_run and history_file.exists():
            try:
                existing_history, invalid_history = _read_history_entries(history_file)
            except HistoryReadError as exc:
                print(f"[ERROR] {exc}")
                print("[ERROR] Refusing to organize because undo history cannot be read safely.")
                return []
            # Preserve invalid entries in a sidecar so they are not lost.
            if invalid_history:
                sidecar = history_file.with_suffix(history_file.suffix + ".invalid")
                try:
                    _write_history(sidecar, invalid_history)  # type: ignore[arg-type]
                    print(f"[WARN] Invalid undo entries preserved in {sidecar.name}.")
                except OSError:
                    print("[WARN] Could not preserve invalid undo entries.")
            existing_history = _normalize_history_entries(existing_history)
            if existing_history:
                pending_batches = len({e.get("batch_id", "legacy") for e in existing_history})
                print(
                    f"[INFO]    Existing undo log contains {len(existing_history)} pending move(s)"
                    f" across {pending_batches} batch(es); new moves will be appended."
                )

        review: list[tuple[Path, Decision]] = []

        # Use model's configured extraction size when available.
        bundle = load_model(model_path)
        max_chars = bundle.metadata.max_chars if bundle else 1500

        for item in sorted(target_dir.iterdir()):
            if not item.is_file() or item.name.startswith("."):
                continue
            if _is_internal_file(item, target_dir, history_file, model_path):
                continue
            if item.suffix.lower() not in SUPPORTED_SUFFIXES:
                print(f"[SKIP]    {item.name} (unsupported format)")
                continue

            text = extract_text(item, max_chars=max_chars)
            decision = classify_file(item, text, model_path=model_path)

            if decision.status == "fallback":
                reason = decision.reason
                detail = f", confidence {decision.confidence:.0%}" if decision.confidence > 0 else ""
                print(f"[SKIP]    {item.name} ({reason}{detail})")
                continue

            if decision.status == "review":
                review.append((item, decision))
                alt_text = ""
                if decision.alternatives:
                    shown = [(lbl, score) for lbl, score in decision.alternatives if lbl != decision.label][:2]
                    if shown:
                        alt_text = " | alternatives: " + ", ".join(f"{lbl} ({score:.0%})" for lbl, score in shown)
                print(
                    f"[REVIEW]  {item.name} -> {decision.label} "
                    f"({decision.reason}){alt_text}"
                )
                continue

            dest_folder = target_dir / decision.label
            # In dry-run, do NOT create directories.
            if not dry_run:
                try:
                    dest_folder = _ensure_category_dir(target_dir, decision.label)
                except FileExistsError as exc:
                    print(f"[ERROR]   {item.name}: {exc}")
                    continue
            dest_display = f"{decision.label}/{item.name}"

            if dry_run:
                # Simulate destination name without touching filesystem.
                candidate = dest_folder / item.name
                if candidate.exists():
                    # Compute a display-only unique name without creating files.
                    stem, suffix = candidate.stem, candidate.suffix
                    n = 1
                    while (dest_folder / f"{stem}_{n}{suffix}").exists():
                        n += 1
                    dest_display = f"{decision.label}/{stem}_{n}{suffix}"
                print(
                    f"[DRY RUN] {item.name}\n       -> {dest_display} "
                    f"({decision.reason})"
                )
                continue

            reserved = reserve_destination(dest_folder, item.name)
            try:
                shutil.move(str(item), str(reserved))
            except Exception as exc:
                _release_reserved(reserved)
                print(f"[ERROR]   Could not move {item.name}: {exc}")
                # Persist moves already completed so they are recoverable.
                if moves:
                    _write_history(history_file, existing_history + moves)
                    print(f"[WARN]    Saved {len(moves)} completed move(s) before failure.")
                return moves

            move_entry = {
                "src": str(item),
                "dst": str(reserved),
                "batch_id": batch_id,
                "timestamp": batch_timestamp,
            }
            moves.append(move_entry)
            # Incremental history write: every successful move is recoverable.
            try:
                _write_history(history_file, existing_history + moves)
            except Exception as exc:
                print(f"[ERROR]   Moved {item.name} but could not update undo log: {exc}")
                print("[ERROR]   Stopping to avoid untracked moves.")
                return moves
            print(f"[MOVED]   {item.name} -> {decision.label}/{reserved.name}")

        if dry_run and review:
            print(f"\n{len(review)} file(s) need manual review before organizing.")

        if not dry_run:
            if moves:
                print(f"\nSaved {len(moves)} move(s) to undo log (batch {batch_id}).")
            elif not existing_history:
                # No moves and no prior history: leave existing file alone.
                pass

        return moves
    finally:
        if lock_fd is not None:
            _release_lock(lock_fd, lock_file)


def _pending_batches(entries: list[dict[str, str]]) -> list[str]:
    seen: list[str] = []
    for entry in entries:
        bid = entry.get("batch_id") if isinstance(entry.get("batch_id"), str) else "legacy"
        bid = bid or "legacy"
        if bid not in seen:
            seen.append(bid)
    return seen


def undo(
    history_file: Path | None = None,
    *,
    batch_id: str | None = None,
    all_batches: bool = False,
) -> None:
    """Restore files from the undo log.

    By default restores only the latest pending batch (safer when multiple runs
    have accumulated). Use ``all_batches=True`` to restore every pending batch.
    """
    history_file = Path(history_file) if history_file is not None else HISTORY_FILE
    if not history_file.exists():
        print("Nothing to undo.")
        return

    try:
        entries, invalid = _read_history_entries(history_file)
    except HistoryReadError as exc:
        print(f"[WARN] {exc}")
        return
    if not entries and not invalid:
        print("Nothing to undo.")
        return

    entries = _normalize_history_entries(entries)
    batches = _pending_batches(entries)
    if not entries:
        print("Nothing to undo.")
        return

    if batch_id is not None:
        if batch_id not in batches:
            print(f"[WARN] Batch not found in undo log: {batch_id}")
            return
        selected = {batch_id}
    elif all_batches:
        selected = set(batches)
    else:
        selected = {batches[-1]}  # latest pending batch
        if len(batches) > 1:
            print(f"[INFO]    Undoing latest pending batch: {batches[-1]} ({len(batches)-1} older batch(es) remain).")

    remaining: list[dict[str, str]] = []
    restored = 0
    attempted = 0
    for move in reversed(entries):
        move_batch = move.get("batch_id", "legacy")
        if move_batch not in selected:
            remaining.append(move)
            continue
        attempted += 1
        src_raw = move.get("src")
        dst_raw = move.get("dst")
        if not isinstance(src_raw, str) or not isinstance(dst_raw, str) or not src_raw or not dst_raw:
            remaining.append(move)
            continue
        src = Path(src_raw)
        dst = Path(dst_raw)

        if not dst.exists():
            print(f"[SKIP]    Missing file, cannot restore: {dst.name}")
            remaining.append(move)
            continue
        if not dst.is_file():
            print(f"[SKIP]    Not a regular file, cannot restore: {dst}")
            remaining.append(move)
            continue

        target = src
        if target.exists():
            try:
                target = get_unique_destination(src.parent, src.name)
            except OSError as exc:
                print(f"[WARN]    Could not reserve restore target for {dst.name}: {exc}")
                remaining.append(move)
                continue

        try:
            target.parent.mkdir(parents=True, exist_ok=True)
            shutil.move(str(dst), str(target))
            print(f"[RESTORED] {dst.name} -> {target}")
            restored += 1
        except OSError as exc:
            print(f"[WARN]    Could not restore {dst.name}: {exc}")
            remaining.append(move)

    remaining.reverse()
    # Keep invalid entries by preserving them in sidecar (already done) but do not
    # discard unresolved valid entries.
    if remaining:
        _write_history(history_file, remaining)
        unresolved_selected = [m for m in remaining if m.get("batch_id", "legacy") in selected]
        if unresolved_selected:
            print(f"Partial undo: {restored}/{attempted} restored, {len(unresolved_selected)} move(s) remain in selected batch.")
        else:
            print(f"Undo complete for selected batch. {len(remaining)} move(s) remain in other pending batch(es).")
    else:
        # Keep file as empty list for backward-compatible "nothing pending" state.
        _write_history(history_file, [])
        if restored:
            print("Undo complete.")
        else:
            print("Nothing to undo.")


def _build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description="Sort study files locally.")
    parser.add_argument(
        "--run",
        action="store_true",
        help="Actually move files (default is dry-run)",
    )
    parser.add_argument(
        "--undo",
        action="store_true",
        help="Undo the latest pending organization batch (use --all-batches to undo everything)",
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
        "--train",
        action="store_true",
        help="Train the ML model from sorted category folders",
    )
    parser.add_argument(
        "--evaluate",
        action="store_true",
        help="Evaluate the dataset/model without retraining",
    )
    parser.add_argument(
        "--target",
        type=Path,
        default=TARGET_DIR,
        help=f"Directory to organize (default: {TARGET_DIR})",
    )
    parser.add_argument(
        "--model",
        type=Path,
        default=MODEL_PATH,
        help=f"Model file path (default: {MODEL_PATH})",
    )
    parser.add_argument(
        "--history",
        type=Path,
        default=HISTORY_FILE,
        help=f"Undo log path (default: {HISTORY_FILE})",
    )
    return parser


def main(argv: list[str] | None = None) -> None:
    args = _build_parser().parse_args(argv)

    if args.train:
        train_model(args.target, model_path=args.model)
    elif args.evaluate:
        from ml_classifier import load_model
        bundle = load_model(args.model)
        max_chars = bundle.metadata.max_chars if bundle else 1500
        filename_weight = bundle.metadata.filename_weight if bundle else 3
        calibrate = bundle.metadata.calibrated if bundle else None
        dataset = load_dataset(args.target, max_chars=max_chars, filename_weight=filename_weight)
        evaluate_dataset(dataset, calibrate=calibrate, model_path=args.model)
    elif args.undo:
        undo(
            history_file=args.history,
            batch_id=args.batch_id,
            all_batches=args.all_batches,
        )
    else:
        organize(
            dry_run=not args.run,
            target_dir=args.target,
            history_file=args.history,
            model_path=args.model,
        )


if __name__ == "__main__":
    main()
