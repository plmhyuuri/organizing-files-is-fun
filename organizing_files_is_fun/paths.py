"""Default filesystem locations and one-time legacy state migration.

State lives under ``$XDG_DATA_HOME/organizing_files_is_fun`` (falling back to
``~/.local/share/organizing_files_is_fun``).  The older flat files under
``~/.local/share`` are only migrated once, before the first non-preview command,
and are never overwritten or followed through symlinks.
"""

from __future__ import annotations

import json
import os
import secrets
import stat
from dataclasses import dataclass
from datetime import datetime, timezone
from pathlib import Path

from . import fs_safety as safety

APP_DIR_NAME = "organizing_files_is_fun"

HISTORY_FILENAME = "history.json"
RULES_FILENAME = "rules.json"
MODEL_FILENAME = "model.joblib"
DOCS_MODEL_FILENAME = "docs_model.joblib"
STATE_LOCK_FILENAME = "file_sorter.lock"
MIGRATION_LOCK_FILENAME = ".migration.lock"

LEGACY_HISTORY_FILENAME = "file_sorter_history.json"
LEGACY_RULES_FILENAME = "file_sorter_rules.json"
LEGACY_MODEL_FILENAME = "file_sorter_model.joblib"
LEGACY_DOCS_MODEL_FILENAME = "file_sorter_docs_model.joblib"
LEGACY_STATE_LOCK_FILENAME = "file_sorter.lock"


def xdg_data_home() -> Path:
    """Return the XDG data home, ignoring empty/relative/tilde-prefixed values."""
    raw = os.environ.get("XDG_DATA_HOME", "")
    if raw:
        candidate = Path(raw)
        if candidate.is_absolute():
            return candidate
    return Path.home() / ".local" / "share"


def legacy_data_home() -> Path:
    """Old releases always wrote directly under ``~/.local/share``."""
    return Path.home() / ".local" / "share"


def state_dir() -> Path:
    return xdg_data_home() / APP_DIR_NAME


def default_history_file() -> Path:
    return state_dir() / HISTORY_FILENAME


def default_rules_file() -> Path:
    return state_dir() / RULES_FILENAME


def default_model_path() -> Path:
    return state_dir() / MODEL_FILENAME


def default_docs_model_path() -> Path:
    return state_dir() / DOCS_MODEL_FILENAME


def default_state_lock_path() -> Path:
    return state_dir() / STATE_LOCK_FILENAME


def legacy_history_file() -> Path:
    return legacy_data_home() / LEGACY_HISTORY_FILENAME


def legacy_rules_file() -> Path:
    return legacy_data_home() / LEGACY_RULES_FILENAME


def legacy_model_path() -> Path:
    return legacy_data_home() / LEGACY_MODEL_FILENAME


def legacy_docs_model_path() -> Path:
    return legacy_data_home() / LEGACY_DOCS_MODEL_FILENAME


def legacy_state_lock_path() -> Path:
    return legacy_data_home() / LEGACY_STATE_LOCK_FILENAME


def migration_marker_path(history_file: Path | None = None) -> Path:
    target = Path(history_file) if history_file is not None else default_history_file()
    return target.with_name("." + target.name + ".migration.json")


@dataclass(frozen=True)
class MigrationResult:
    """Outcome of one ``migrate_legacy_state`` invocation."""

    migrated: tuple[Path, ...] = ()
    conflicts: tuple[Path, ...] = ()
    skipped: tuple[Path, ...] = ()
    errors: tuple[str, ...] = ()
    marker_written: bool = False
    already_migrated: bool = False


def _legacy_history_group() -> list[tuple[Path, Path]]:
    """History plus its journal, lock and sidecar backups form one group."""
    legacy_history = legacy_history_file()
    new_history = default_history_file()
    legacy_dir = legacy_data_home()
    group: list[tuple[Path, Path]] = []

    fixed = [
        (legacy_history, new_history),
        (
            legacy_history.with_name(legacy_history.name + ".journal.json"),
            new_history.with_name(new_history.name + ".journal.json"),
        ),
        (
            legacy_history.with_name(legacy_history.name + ".lock"),
            new_history.with_name(new_history.name + ".lock"),
        ),
    ]
    for src, dst in fixed:
        if os.path.lexists(src):
            group.append((src, dst))

    # Preserve legacy corrupt-history and invalid-entry sidecars too. They are
    # sibling files named ``file_sorter_history.json.<stamp>.<tag>``.
    prefix = LEGACY_HISTORY_FILENAME + "."
    if legacy_dir.is_dir():
        try:
            entries = sorted(legacy_dir.iterdir(), key=lambda item: item.name)
        except OSError:
            entries = []
        for entry in entries:
            name = entry.name
            if not name.startswith(prefix):
                continue
            suffix = name[len(prefix) :]
            if not (suffix.endswith(".corrupt") or suffix.endswith(".invalid")):
                continue
            if not any(src == entry for src, _ in group):
                group.append((entry, new_history.with_name(HISTORY_FILENAME + "." + suffix)))
    return group


def _legacy_artifact_plan() -> list[tuple[Path, Path]]:
    """Return all existing ``(legacy_source, xdg_destination)`` pairs."""
    plan = _legacy_history_group()
    for src, dst in (
        (legacy_rules_file(), default_rules_file()),
        (legacy_model_path(), default_model_path()),
        (legacy_docs_model_path(), default_docs_model_path()),
        (legacy_state_lock_path(), default_state_lock_path()),
    ):
        if os.path.lexists(src):
            plan.append((src, dst))
    return plan


def _legacy_migration_groups() -> list[list[tuple[Path, Path]]]:
    groups: list[list[tuple[Path, Path]]] = []
    history_group = _legacy_history_group()
    if history_group:
        groups.append(history_group)
    for src, dst in (
        (legacy_rules_file(), default_rules_file()),
        (legacy_model_path(), default_model_path()),
        (legacy_docs_model_path(), default_docs_model_path()),
        (legacy_state_lock_path(), default_state_lock_path()),
    ):
        if os.path.lexists(src):
            groups.append([(src, dst)])
    return groups


@dataclass
class _PreparedCopy:
    src: Path
    dst: Path
    src_identity: dict[str, int]
    digest: str
    temp: safety.Reservation


def _remove_owned_path(path: Path, dev: int, ino: int) -> None:
    try:
        st = os.lstat(path)
    except OSError:
        return
    if stat.S_ISREG(st.st_mode) and int(st.st_dev) == dev and int(st.st_ino) == ino:
        try:
            os.unlink(path)
            safety.fsync_directory(path.parent)
        except OSError:
            pass


def _cleanup_prepared(prepared: list[_PreparedCopy]) -> None:
    for item in prepared:
        safety.release_reservation(item.temp, require_empty=False)


def _migrate_group(
    group: list[tuple[Path, Path]],
) -> tuple[list[Path], list[Path], list[Path], list[str]]:
    """Atomically publish and then remove one group of legacy state files."""
    migrated: list[Path] = []
    conflicts: list[Path] = []
    skipped: list[Path] = []
    errors: list[str] = []

    sources: list[tuple[Path, Path, os.stat_result]] = []
    blocked = False
    for src, dst in group:
        try:
            st = os.lstat(src)
        except OSError as exc:
            errors.append(f"{src}: {exc}")
            blocked = True
            continue
        if not stat.S_ISREG(st.st_mode):
            skipped.append(src)
            blocked = True
        elif os.path.lexists(dst):
            conflicts.append(src)
            blocked = True
        else:
            sources.append((src, dst, st))
    if errors or blocked:
        return migrated, conflicts, skipped, errors

    prepared: list[_PreparedCopy] = []
    try:
        for src, dst, src_stat in sources:
            dst.parent.mkdir(parents=True, exist_ok=True)
            temp_name = f".{dst.name}.migration-{secrets.token_hex(8)}.tmp"
            temp = safety.reserve_destination(dst.parent, temp_name)
            try:
                digest = safety.copy_file_verified(
                    src, temp, safety.stat_identity(src_stat)
                )
                # State files are private to the user, matching the atomic
                # state writers used for new history/rules/model files.
                os.chmod(temp.path, 0o600, follow_symlinks=False)
            except BaseException:
                safety.release_reservation(temp, require_empty=False)
                raise
            prepared.append(
                _PreparedCopy(
                    src=src,
                    dst=dst,
                    src_identity=safety.stat_identity(src_stat),
                    digest=digest,
                    temp=temp,
                )
            )
            if os.path.lexists(dst):
                conflicts.append(src)
        if conflicts:
            _cleanup_prepared(prepared)
            return migrated, conflicts, skipped, errors
    except OSError as exc:
        _cleanup_prepared(prepared)
        return migrated, conflicts, skipped, [str(exc)]

    published: list[_PreparedCopy] = []
    try:
        for item in prepared:
            if os.path.lexists(item.dst):
                conflicts.append(item.src)
                break
            try:
                # Hard-linking publishes the complete inode atomically without
                # ever replacing a concurrently-created destination.
                os.link(item.temp.path, item.dst, follow_symlinks=False)
            except FileExistsError:
                conflicts.append(item.src)
                break
            except OSError as exc:
                raise OSError(
                    f"Could not publish migrated state without overwriting {item.dst}: {exc}"
                ) from exc
            try:
                dst_stat = os.lstat(item.dst)
            except OSError as exc:
                raise OSError(f"Migrated destination disappeared: {item.dst}") from exc
            if (
                not stat.S_ISREG(dst_stat.st_mode)
                or int(dst_stat.st_dev) != item.temp.dev
                or int(dst_stat.st_ino) != item.temp.ino
            ):
                raise OSError(
                    f"Migrated destination changed during copy: {item.dst}"
                )
            published.append(item)

        if conflicts:
            for item in published:
                _remove_owned_path(item.dst, item.temp.dev, item.temp.ino)
            _cleanup_prepared(prepared)
            return migrated, conflicts, skipped, errors

        # Remove hidden temporary links; published destinations keep the inode.
        _cleanup_prepared(prepared)
        if published:
            safety.fsync_directory(published[0].dst.parent)

        # Verify every source still matches what was copied before removing any.
        for item in prepared:
            try:
                current = os.lstat(item.src)
            except OSError as exc:
                raise OSError(f"Legacy source disappeared during migration: {item.src}") from exc
            if (
                not stat.S_ISREG(current.st_mode)
                or safety.stat_identity(current) != item.src_identity
                or safety.sha256_file(item.src) != item.digest
            ):
                raise OSError(f"Legacy source changed during migration: {item.src}")

        for item in prepared:
            try:
                os.unlink(item.src)
                safety.fsync_directory(item.src.parent)
            except OSError as exc:
                errors.append(f"Could not remove legacy state after migration: {item.src}: {exc}")
            migrated.append(item.dst)
        return migrated, conflicts, skipped, errors
    except OSError as exc:
        for item in published:
            _remove_owned_path(item.dst, item.temp.dev, item.temp.ino)
        _cleanup_prepared(prepared)
        errors.append(str(exc))
        return migrated, conflicts, skipped, errors


def migrate_legacy_state() -> MigrationResult:
    """One-time migration of legacy flat state into the XDG bundle.

    No-op when no legacy files exist or when the migration marker is already
    present.  History and its journal/lock/backups migrate as an atomic group.
    Existing XDG destinations are never overwritten and non-regular legacy paths
    (including symlinks) are skipped without following them.  Conflicts and
    skipped paths are recorded in the migration marker and are not retried
    automatically.
    """
    marker = migration_marker_path(default_history_file())
    if os.path.lexists(marker):
        return MigrationResult(already_migrated=True)

    if not _legacy_artifact_plan():
        return MigrationResult()

    state_root = state_dir()
    try:
        state_root.mkdir(parents=True, exist_ok=True)
        lock_fd = safety.acquire_lock(state_root / MIGRATION_LOCK_FILENAME)
    except OSError as exc:
        return MigrationResult(errors=(f"could not acquire migration lock: {exc}",))

    try:
        if os.path.lexists(marker):
            return MigrationResult(already_migrated=True)
        groups = _legacy_migration_groups()
        if not groups:
            return MigrationResult()

        migrated: list[Path] = []
        conflicts: list[Path] = []
        skipped: list[Path] = []
        errors: list[str] = []
        for group in groups:
            group_migrated, group_conflicts, group_skipped, group_errors = _migrate_group(group)
            migrated.extend(group_migrated)
            conflicts.extend(group_conflicts)
            skipped.extend(group_skipped)
            errors.extend(group_errors)
            if group_errors:
                break

        if errors:
            return MigrationResult(
                migrated=tuple(migrated),
                conflicts=tuple(conflicts),
                skipped=tuple(skipped),
                errors=tuple(errors),
            )

        marker_payload = {
            "version": 1,
            "completed_at": datetime.now(timezone.utc).isoformat(),
            "migrated": [str(path) for path in migrated],
            "conflicts": [str(path) for path in conflicts],
            "skipped": [str(path) for path in skipped],
        }
        try:
            safety.atomic_write_text(
                marker,
                json.dumps(marker_payload, indent=2, ensure_ascii=False) + "\n",
            )
        except OSError as exc:
            return MigrationResult(
                migrated=tuple(migrated),
                conflicts=tuple(conflicts),
                skipped=tuple(skipped),
                errors=(f"could not write migration marker: {exc}",),
            )
        return MigrationResult(
            migrated=tuple(migrated),
            conflicts=tuple(conflicts),
            skipped=tuple(skipped),
            marker_written=True,
        )
    finally:
        safety.release_lock(lock_fd)
