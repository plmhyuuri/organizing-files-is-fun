import hashlib
import json
import os
import stat
from pathlib import Path

import pytest

import fs_safety as safety
import main
from extractor import extract_text
from ml_classifier import _save_bundle, load_dataset


def _write(path: Path, content: str) -> Path:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(content, encoding="utf-8")
    return path


def _organize(base: Path, history: Path, **kwargs):
    return main.organize(
        dry_run=False,
        target_dir=base,
        history_file=history,
        model_path=kwargs.pop("model_path", history.parent / "missing.joblib"),
        **kwargs,
    )


# S1: lock creation must not follow symlinks or truncate unrelated files.

def test_symlink_target_lock_is_rejected_without_touching_victim(tmp_path: Path, sample_rules):
    victim = _write(tmp_path / "victim.txt", "do not touch")
    base = tmp_path / "docs"
    base.mkdir()
    _write(base / "sat_lock.txt", "collegeboard practice")
    lock = base / ".file_sorter.lock"
    lock.symlink_to(victim)

    moves = _organize(base, tmp_path / "history.json")

    assert moves == []
    assert victim.read_text(encoding="utf-8") == "do not touch"
    assert lock.is_symlink()
    assert (base / "sat_lock.txt").exists()


def test_symlink_history_lock_is_rejected_without_touching_victim(tmp_path: Path, sample_rules):
    victim = _write(tmp_path / "victim.txt", "do not touch")
    history = _write(tmp_path / "history.json", "[]")
    history_lock = main._history_lock_path(history)
    history_lock.symlink_to(victim)
    base = tmp_path / "docs"
    base.mkdir()
    _write(base / "sat_lock.txt", "collegeboard practice")

    moves = _organize(base, history)

    assert moves == []
    assert victim.read_text(encoding="utf-8") == "do not touch"
    assert history_lock.is_symlink()
    assert (base / "sat_lock.txt").exists()


def test_acquire_lock_rejects_symlink_and_non_regular_files(tmp_path: Path):
    victim = _write(tmp_path / "victim.txt", "do not touch")
    link = tmp_path / "lock"
    link.symlink_to(victim)
    with pytest.raises(OSError):
        safety.acquire_lock(link)
    assert victim.read_text(encoding="utf-8") == "do not touch"

    directory = tmp_path / "lock_dir"
    directory.mkdir()
    with pytest.raises(OSError):
        safety.acquire_lock(directory)


# S2: shared history lock serializes history mutations across targets and undo.

def test_history_lock_blocks_concurrent_organize_and_undo(tmp_path: Path, sample_rules, capsys):
    base = tmp_path / "docs"
    base.mkdir()
    _write(base / "a_sat.txt", "collegeboard practice test")
    history = tmp_path / "history.json"
    assert len(_organize(base, history)) == 1
    before_text = history.read_text(encoding="utf-8")
    moved = base / "SAT" / "a_sat.txt"

    history_lock = main._history_lock_path(history)
    fd = main._acquire_lock(history_lock)
    try:
        other = tmp_path / "other"
        other.mkdir()
        _write(other / "b_sat.txt", "collegeboard practice test two")
        moves = _organize(other, history)
        assert moves == []
        assert (other / "b_sat.txt").exists()
        assert history.read_text(encoding="utf-8") == before_text

        main.undo(history_file=history)
        assert moved.exists()
        assert history.read_text(encoding="utf-8") == before_text
    finally:
        main._release_lock(fd, history_lock)

    out = capsys.readouterr().out
    assert "active" in out.lower()
    main.undo(history_file=history)
    assert (base / "a_sat.txt").exists()
    assert json.loads(history.read_text(encoding="utf-8")) == []


def test_two_targets_share_history_without_losing_entries(tmp_path: Path, sample_rules):
    history = tmp_path / "history.json"
    first = tmp_path / "one"
    second = tmp_path / "two"
    first.mkdir()
    second.mkdir()
    _write(first / "a_sat.txt", "collegeboard practice one")
    _write(second / "b_sat.txt", "collegeboard practice two")

    assert len(_organize(first, history)) == 1
    assert len(_organize(second, history)) == 1
    entries = json.loads(history.read_text(encoding="utf-8"))
    assert {Path(e["src"]).name for e in entries} == {"a_sat.txt", "b_sat.txt"}


# S3: new history paths are absolute; legacy relative entries are refused.

def test_relative_target_records_absolute_paths_and_undo_from_other_cwd(
    tmp_path: Path, monkeypatch, sample_rules
):
    base = tmp_path / "docs"
    base.mkdir()
    _write(base / "sat_cwd.txt", "collegeboard practice")

    monkeypatch.chdir(tmp_path)
    moves = main.organize(
        dry_run=False,
        target_dir=Path("docs"),
        history_file=Path("history.json"),
        model_path=Path("missing.joblib"),
    )
    assert len(moves) == 1
    entry = moves[0]
    assert Path(entry["src"]).is_absolute()
    assert Path(entry["dst"]).is_absolute()
    assert Path(entry["src"]) == (base / "sat_cwd.txt").resolve()
    assert Path(entry["dst"]).parent == (base / "SAT").resolve()

    elsewhere = tmp_path / "elsewhere"
    elsewhere.mkdir()
    monkeypatch.chdir(elsewhere)
    main.undo(history_file=tmp_path / "history.json")

    assert (base / "sat_cwd.txt").read_text(encoding="utf-8") == "collegeboard practice"


def test_undo_refuses_legacy_relative_entries(tmp_path: Path, capsys):
    base = tmp_path / "docs"
    moved = _write(base / "SAT" / "old.txt", "legacy content")
    history = _write(
        tmp_path / "history.json",
        json.dumps([{"src": "old.txt", "dst": str(moved)}]),
    )

    main.undo(history_file=history)

    assert moved.exists()
    remaining = json.loads(history.read_text(encoding="utf-8"))
    assert len(remaining) == 1
    assert "relative" in capsys.readouterr().out.lower()


# S4: lightweight journal recovers interrupted moves idempotently.

def test_journal_recovers_move_after_history_write_failure(tmp_path: Path, sample_rules, monkeypatch):
    base = tmp_path / "docs"
    base.mkdir()
    source = _write(base / "sat_recover.txt", "collegeboard practice")
    history = tmp_path / "history.json"
    journal = main._history_journal_path(history)
    real_write_history = main._write_history
    calls = {"n": 0}

    def fail_first(path, entries):
        calls["n"] += 1
        if calls["n"] == 1:
            raise OSError("simulated history write failure")
        return real_write_history(path, entries)

    monkeypatch.setattr(main, "_write_history", fail_first)
    moves = _organize(base, history)

    assert moves == []
    assert not source.exists()
    moved = base / "SAT" / "sat_recover.txt"
    assert moved.exists()
    assert journal.exists()

    monkeypatch.setattr(main, "_write_history", real_write_history)
    assert _organize(base, history) == []
    assert not journal.exists()
    entries = json.loads(history.read_text(encoding="utf-8"))
    assert len(entries) == 1
    assert entries[0]["dst"] == str(moved)

    # Recovery is idempotent: running again does not duplicate the entry.
    assert _organize(base, history) == []
    assert len(json.loads(history.read_text(encoding="utf-8"))) == 1


def test_recovery_after_history_write_does_not_duplicate_entry(
    tmp_path: Path, sample_rules, monkeypatch
):
    base = tmp_path / "docs"
    base.mkdir()
    _write(base / "sat_dup.txt", "collegeboard practice")
    history = tmp_path / "history.json"
    journal = main._history_journal_path(history)
    real_clear = main._clear_journal
    crashed = {"done": False}

    def crash_before_clear(journal_file):
        if not crashed["done"]:
            crashed["done"] = True
            raise OSError("simulated crash before clearing journal")
        return real_clear(journal_file)

    monkeypatch.setattr(main, "_clear_journal", crash_before_clear)
    assert _organize(base, history) == []
    assert len(json.loads(history.read_text(encoding="utf-8"))) == 1
    assert journal.exists()

    monkeypatch.setattr(main, "_clear_journal", real_clear)
    assert _organize(base, history) == []
    assert not journal.exists()
    assert len(json.loads(history.read_text(encoding="utf-8"))) == 1


def test_recovery_after_crash_between_move_and_journal_phase_update(
    tmp_path: Path, sample_rules, monkeypatch
):
    base = tmp_path / "docs"
    base.mkdir()
    source = _write(base / "sat_phase.txt", "collegeboard practice")
    history = tmp_path / "history.json"
    journal = main._history_journal_path(history)
    real_write_journal = main._write_journal

    def fail_promoted_journal(journal_file, transaction):
        if transaction.get("phase") == "promoted":
            raise OSError("simulated crash before journal update")
        return real_write_journal(journal_file, transaction)

    monkeypatch.setattr(main, "_write_journal", fail_promoted_journal)
    assert _organize(base, history) == []
    assert not source.exists()
    assert (base / "SAT" / "sat_phase.txt").exists()
    assert json.loads(journal.read_text(encoding="utf-8"))["phase"] == "prepared"

    monkeypatch.setattr(main, "_write_journal", real_write_journal)
    assert _organize(base, history) == []
    assert not journal.exists()
    assert len(json.loads(history.read_text(encoding="utf-8"))) == 1


def test_ambiguous_journal_fails_closed_and_is_retained(tmp_path: Path, capsys):
    base = tmp_path / "docs"
    base.mkdir()
    source = _write(base / "sat_ambig.txt", "collegeboard practice")
    external = _write(base / "SAT" / "sat_ambig.txt", "external replacement")
    history = tmp_path / "history.json"
    journal = main._history_journal_path(history)
    source_stat = os.lstat(source)
    transaction = {
        "version": 1,
        "op": "move",
        "move_id": "test-move",
        "phase": "prepared",
        "mode": "copy",
        "src": str(source),
        "dst": str(external),
        "src_identity": safety.stat_identity(source_stat),
        "placeholder": {"dev": int(source_stat.st_dev), "ino": 999999999},
        "temp": None,
        "temp_reservation": None,
        "digest": None,
        "result_identity": None,
        "batch_id": "batch",
        "timestamp": "2026-01-01T00:00:00+00:00",
    }
    journal.write_text(json.dumps(transaction), encoding="utf-8")

    moves = _organize(base, history)

    assert moves == []
    assert source.read_text(encoding="utf-8") == "collegeboard practice"
    assert external.read_text(encoding="utf-8") == "external replacement"
    assert journal.exists()
    assert "Could not safely" in capsys.readouterr().out


# S5: undo verifies destination identity before restoring.

def test_undo_refuses_replaced_destination(tmp_path: Path, sample_rules):
    base = tmp_path / "docs"
    base.mkdir()
    _write(base / "sat_replace.txt", "original moved content")
    history = tmp_path / "history.json"
    moves = _organize(base, history)
    moved = Path(moves[0]["dst"])
    moved.unlink()
    _write(moved, "unrelated replacement")

    main.undo(history_file=history)

    assert moved.read_text(encoding="utf-8") == "unrelated replacement"
    assert not (base / "sat_replace.txt").exists()
    assert len(json.loads(history.read_text(encoding="utf-8"))) == 1


def test_undo_refuses_modified_destination(tmp_path: Path, sample_rules):
    base = tmp_path / "docs"
    base.mkdir()
    _write(base / "sat_modified.txt", "original moved content")
    history = tmp_path / "history.json"
    moves = _organize(base, history)
    moved = Path(moves[0]["dst"])
    moved.write_text("original moved content plus edits", encoding="utf-8")

    main.undo(history_file=history)

    assert moved.read_text(encoding="utf-8") == "original moved content plus edits"
    assert not (base / "sat_modified.txt").exists()
    assert len(json.loads(history.read_text(encoding="utf-8"))) == 1


# S6: undo destinations are atomically reserved and replacements are never deleted.

def test_undo_uses_unique_reserved_path_when_source_is_occupied(tmp_path: Path, sample_rules):
    base = tmp_path / "docs"
    base.mkdir()
    _write(base / "sat_occupied.txt", "moved content")
    history = tmp_path / "history.json"
    moves = _organize(base, history)
    moved = Path(moves[0]["dst"])
    occupied = _write(base / "sat_occupied.txt", "new occupant")

    main.undo(history_file=history)

    assert occupied.read_text(encoding="utf-8") == "new occupant"
    restored = base / "sat_occupied_1.txt"
    assert restored.read_text(encoding="utf-8") == "moved content"
    assert not moved.exists()
    assert json.loads(history.read_text(encoding="utf-8")) == []


def test_release_reservation_never_deletes_replacement_file(tmp_path: Path):
    reservation = safety.reserve_destination(tmp_path / "dest", "file.txt")
    reservation.path.unlink()
    _write(reservation.path, "replacement")

    safety.release_reservation(reservation)

    assert reservation.path.read_text(encoding="utf-8") == "replacement"


def test_failed_undo_does_not_delete_replaced_reservation(
    tmp_path: Path, sample_rules, monkeypatch
):
    base = tmp_path / "docs"
    base.mkdir()
    _write(base / "sat_race.txt", "original moved content")
    history = tmp_path / "history.json"
    moves = _organize(base, history)
    moved = Path(moves[0]["dst"])
    target = base / "sat_race.txt"
    real_move = main.shutil.move

    def racy_move(src, dst):
        Path(dst).unlink()
        _write(Path(dst), "external sentinel")
        raise OSError("simulated failure after replacement")

    monkeypatch.setattr(main.shutil, "move", racy_move)
    main.undo(history_file=history)

    assert Path(moved).read_text(encoding="utf-8") == "original moved content"
    assert target.read_text(encoding="utf-8") == "external sentinel"
    assert len(json.loads(history.read_text(encoding="utf-8"))) == 1
    monkeypatch.setattr(main.shutil, "move", real_move)


# S7: symlinks are skipped during scanning, training, extraction and undo.

def test_symlink_source_is_skipped_and_external_target_untouched(
    tmp_path: Path, sample_rules, capsys
):
    base = tmp_path / "docs"
    base.mkdir()
    outside = _write(tmp_path / "outside.txt", "collegeboard external content")
    link = base / "sat_link.txt"
    link.symlink_to(outside)

    moves = _organize(base, tmp_path / "history.json")

    assert moves == []
    assert outside.read_text(encoding="utf-8") == "collegeboard external content"
    assert link.is_symlink()
    assert not (base / "SAT" / "sat_link.txt").exists()
    assert extract_text(link) == ""
    assert "symlink" in capsys.readouterr().out.lower()


def test_symlinks_are_skipped_in_dataset_discovery(tmp_path: Path):
    dataset = tmp_path / "dataset"
    physics = dataset / "Physics"
    physics.mkdir(parents=True)
    real = _write(physics / "real.txt", "refraction optics lens experiment")
    outside = _write(tmp_path / "outside.txt", "secret outside content")
    link = physics / "link.txt"
    link.symlink_to(outside)

    outside_dir = tmp_path / "outside_category"
    outside_dir.mkdir()
    _write(outside_dir / "secret.txt", "secret category content")
    (dataset / "Escape").symlink_to(outside_dir, target_is_directory=True)

    loaded = load_dataset(dataset)

    assert real in loaded.files
    assert link not in loaded.files
    assert outside not in loaded.files
    assert all("Escape" not in p.parts for p in loaded.files)
    assert extract_text(link) == ""


def test_undo_refuses_symlink_destination(tmp_path: Path, sample_rules):
    base = tmp_path / "docs"
    base.mkdir()
    _write(base / "sat_symlink.txt", "moved content")
    history = tmp_path / "history.json"
    moves = _organize(base, history)
    moved = Path(moves[0]["dst"])
    victim = _write(tmp_path / "victim.txt", "victim content")
    moved.unlink()
    moved.symlink_to(victim)

    main.undo(history_file=history)

    assert victim.read_text(encoding="utf-8") == "victim content"
    assert moved.is_symlink()
    assert not (base / "sat_symlink.txt").exists()
    assert len(json.loads(history.read_text(encoding="utf-8"))) == 1


# S8: corrupt/invalid history backups are unique and failures preserve the original.

def test_corrupt_history_backups_are_unique(tmp_path: Path):
    history = tmp_path / "history.json"
    _write(history, "first corrupt payload")
    main.undo(history_file=history)
    _write(history, "second corrupt payload")
    main.undo(history_file=history)

    backups = sorted(tmp_path.glob("history.json.*.corrupt"))
    assert len(backups) == 2
    assert {p.read_text(encoding="utf-8") for p in backups} == {
        "first corrupt payload",
        "second corrupt payload",
    }


def test_invalid_entry_backups_are_unique(tmp_path: Path):
    base = tmp_path / "docs"
    base.mkdir()
    moved_a = _write(base / "SAT" / "a.txt", "a")
    moved_b = _write(base / "SAT" / "b.txt", "b")
    history = tmp_path / "history.json"

    for index, moved in enumerate((moved_a, moved_b)):
        payload = [
            {"src": str(base / moved.name), "dst": str(moved)},
            {"broken": index},
        ]
        _write(history, json.dumps(payload))
        main.undo(history_file=history)

    sidecars = sorted(tmp_path.glob("history.json.*.invalid"))
    assert len(sidecars) == 2
    recorded = {json.loads(p.read_text(encoding="utf-8"))[0]["broken"] for p in sidecars}
    assert recorded == {0, 1}


def test_backup_failure_preserves_corrupt_history_and_aborts(
    tmp_path: Path, sample_rules, monkeypatch
):
    base = tmp_path / "docs"
    base.mkdir()
    source = _write(base / "sat_keep.txt", "collegeboard practice")
    history = tmp_path / "history.json"
    original = b"{broken json"
    history.write_bytes(original)

    def fail_backup(*args, **kwargs):
        raise OSError("simulated disk full")

    monkeypatch.setattr(main.safety, "write_exclusive_bytes", fail_backup)
    moves = _organize(base, history)

    assert moves == []
    assert history.read_bytes() == original
    assert source.exists()
    assert not list(tmp_path.glob("history.json.*.corrupt"))


def test_backup_failure_preserves_invalid_entry_history_and_aborts(
    tmp_path: Path, sample_rules, monkeypatch
):
    base = tmp_path / "docs"
    base.mkdir()
    source = _write(base / "sat_keep2.txt", "collegeboard practice")
    moved = _write(base / "SAT" / "old.txt", "old")
    history = tmp_path / "history.json"
    original = json.dumps(
        [{"src": str(base / "old.txt"), "dst": str(moved)}, "invalid-entry"]
    ).encode("utf-8")
    history.write_bytes(original)

    def fail_backup(*args, **kwargs):
        raise OSError("simulated disk full")

    monkeypatch.setattr(main.safety, "write_exclusive_bytes", fail_backup)
    moves = _organize(base, history)

    assert moves == []
    assert history.read_bytes() == original
    assert source.exists()
    assert not list(tmp_path.glob("history.json.*.invalid"))


# S9: state writes use securely created same-directory temp files and 0600 modes.

def test_state_writes_ignore_predictable_temp_symlinks(tmp_path: Path, sample_rules):
    victim = _write(tmp_path / "victim.txt", "untouched")
    history = tmp_path / "history.json"
    rules = tmp_path / "rules.json"
    model = tmp_path / "model.joblib"
    predictable = [
        tmp_path / "history.json.tmp",
        tmp_path / "rules.json.tmp",
        tmp_path / "model.joblib.tmp",
    ]
    for path in predictable:
        path.symlink_to(victim)

    main.save_rules({"SAT": ["collegeboard"]}, rules)
    assert stat.S_IMODE(rules.stat().st_mode) == 0o600
    assert victim.read_text(encoding="utf-8") == "untouched"

    _save_bundle({"dummy": True}, model)
    assert stat.S_IMODE(model.stat().st_mode) == 0o600
    assert victim.read_text(encoding="utf-8") == "untouched"

    base = tmp_path / "docs"
    base.mkdir()
    _write(base / "sat_state.txt", "collegeboard practice")
    assert len(_organize(base, history)) == 1
    assert stat.S_IMODE(history.stat().st_mode) == 0o600
    assert victim.read_text(encoding="utf-8") == "untouched"


# S10: configured internal paths are excluded regardless of filename or extension.

def test_internal_file_check_protects_all_configured_state_paths(tmp_path: Path):
    target = tmp_path / "docs"
    target.mkdir()
    history = target / "history_log.txt"
    rules = target / "rules_file.txt"
    model = target / "model_file.txt"
    docs_model = target / "docs_model_file.txt"
    backup = target / "history_log.txt.20260101T000000000000Z-deadbeef.corrupt"
    invalid = target / "history_log.txt.20260101T000000000000Z-deadbeef.invalid"
    for path in (history, rules, model, docs_model, backup, invalid):
        _write(path, "internal")

    protected = [
        history,
        rules,
        model,
        docs_model,
        backup,
        invalid,
        target / ".file_sorter.lock",
        main._history_lock_path(history),
        main._history_journal_path(history),
    ]
    for path in protected:
        assert main._is_internal_file(
            path,
            target,
            history,
            model,
            extra_paths=(rules, docs_model),
        )


def test_configured_internal_files_inside_target_are_not_organized(tmp_path: Path):
    target = tmp_path / "docs"
    target.mkdir()
    history = _write(target / "history_log.txt", "[]")
    rules = target / "rules_file.txt"
    main.save_rules({"SAT": ["collegeboard"]}, rules)
    model = _write(target / "model_file.txt", "not a real model")
    docs_model = _write(target / "docs_model_file.txt", "not a real model")
    backup = _write(
        target / "history_log.txt.20260101T000000000000Z-deadbeef.corrupt",
        "collegeboard old backup",
    )
    invalid = _write(
        target / "history_log.txt.20260101T000000000000Z-deadbeef.invalid",
        "collegeboard old invalid",
    )
    user_file = _write(target / "user_sat.txt", "collegeboard practice")

    moves = main.organize(
        dry_run=False,
        target_dir=target,
        history_file=history,
        rules_file=rules,
        model_path=model,
        docs_model_path=docs_model,
    )

    assert len(moves) == 1
    assert (target / "SAT" / "user_sat.txt").exists()
    assert not user_file.exists()
    for path in (
        history,
        rules,
        model,
        docs_model,
        backup,
        invalid,
        main._history_lock_path(history),
    ):
        assert path.exists()
        assert not (target / "SAT" / path.name).exists()


# S11: cross-filesystem moves use verified temp copy + promotion.

def _force_cross_filesystem(monkeypatch) -> None:
    monkeypatch.setattr(main.safety, "same_filesystem", lambda src, dest: False)


def test_cross_filesystem_move_is_verified_and_undo_restores(
    tmp_path: Path, monkeypatch, sample_rules
):
    _force_cross_filesystem(monkeypatch)
    base = tmp_path / "docs"
    base.mkdir()
    content = "collegeboard practice content"
    source = _write(base / "sat_cross.txt", content)
    history = tmp_path / "history.json"

    moves = _organize(base, history)

    assert len(moves) == 1
    entry = moves[0]
    assert entry["sha256"] == hashlib.sha256(content.encode("utf-8")).hexdigest()
    assert safety.is_valid_identity(entry["identity"])
    moved = Path(entry["dst"])
    assert moved.read_text(encoding="utf-8") == content
    assert not source.exists()
    assert not list(moved.parent.glob(".file_sorter-*.part"))
    assert not main._history_journal_path(history).exists()

    main.undo(history_file=history)

    assert source.read_text(encoding="utf-8") == content
    assert not moved.exists()
    assert json.loads(history.read_text(encoding="utf-8")) == []


def test_cross_filesystem_partial_copy_cleans_owned_artifacts(
    tmp_path: Path, monkeypatch, sample_rules
):
    _force_cross_filesystem(monkeypatch)
    base = tmp_path / "docs"
    base.mkdir()
    source = _write(base / "sat_partial.txt", "collegeboard practice")
    history = tmp_path / "history.json"
    journal = main._history_journal_path(history)

    def partial_copy(src, temp, source_identity):
        Path(temp.path).write_bytes(b"partial")
        raise OSError("simulated copy failure")

    monkeypatch.setattr(main.safety, "copy_file_verified", partial_copy)
    moves = _organize(base, history)

    assert moves == []
    assert source.read_text(encoding="utf-8") == "collegeboard practice"
    assert not (base / "SAT" / "sat_partial.txt").exists()
    assert not list(base.glob("**/.file_sorter-*.part"))
    assert not journal.exists()
    if history.exists():
        assert json.loads(history.read_text(encoding="utf-8")) == []


def test_cross_filesystem_promotion_failure_preserves_source(
    tmp_path: Path, monkeypatch, sample_rules
):
    _force_cross_filesystem(monkeypatch)
    base = tmp_path / "docs"
    base.mkdir()
    source = _write(base / "sat_promote.txt", "collegeboard practice")
    history = tmp_path / "history.json"
    real_replace = os.replace

    def fail_part_replace(src, dst):
        if str(src).endswith(".part"):
            raise OSError("simulated promotion failure")
        return real_replace(src, dst)

    monkeypatch.setattr(main.os, "replace", fail_part_replace)
    moves = _organize(base, history)

    assert moves == []
    assert source.read_text(encoding="utf-8") == "collegeboard practice"
    assert not (base / "SAT" / "sat_promote.txt").exists()
    assert not list(base.glob("**/.file_sorter-*.part"))
    assert not main._history_journal_path(history).exists()


def test_cross_filesystem_does_not_clobber_replaced_destination(
    tmp_path: Path, monkeypatch, sample_rules
):
    _force_cross_filesystem(monkeypatch)
    base = tmp_path / "docs"
    base.mkdir()
    source = _write(base / "sat_external.txt", "collegeboard practice")
    history = tmp_path / "history.json"
    journal = main._history_journal_path(history)
    real_copy = main.safety.copy_file_verified

    def copy_then_replace_destination(src, temp, source_identity):
        digest = real_copy(src, temp, source_identity)
        destination = Path(temp.path).parent / Path(src).name
        destination.unlink()
        destination.write_text("external sentinel", encoding="utf-8")
        return digest

    monkeypatch.setattr(main.safety, "copy_file_verified", copy_then_replace_destination)
    moves = _organize(base, history)

    assert moves == []
    assert source.read_text(encoding="utf-8") == "collegeboard practice"
    assert (base / "SAT" / "sat_external.txt").read_text(encoding="utf-8") == "external sentinel"
    assert not list(base.glob("**/.file_sorter-*.part"))
    assert not journal.exists()


def test_cross_filesystem_source_delete_failure_recovers(
    tmp_path: Path, monkeypatch, sample_rules
):
    _force_cross_filesystem(monkeypatch)
    base = tmp_path / "docs"
    base.mkdir()
    source = _write(base / "sat_delete.txt", "collegeboard practice")
    history = tmp_path / "history.json"
    journal = main._history_journal_path(history)
    real_unlink = os.unlink

    def fail_source_unlink(path, *args, **kwargs):
        if Path(path) == source:
            raise OSError("simulated source delete failure")
        return real_unlink(path, *args, **kwargs)

    monkeypatch.setattr(main.os, "unlink", fail_source_unlink)
    moves = _organize(base, history)

    assert moves == []
    moved = base / "SAT" / "sat_delete.txt"
    assert source.exists()
    assert moved.exists()
    assert journal.exists()

    monkeypatch.setattr(main.os, "unlink", real_unlink)
    assert _organize(base, history) == []
    assert not source.exists()
    assert not journal.exists()
    entries = json.loads(history.read_text(encoding="utf-8"))
    assert len(entries) == 1
    assert entries[0]["dst"] == str(moved)


def test_cross_filesystem_crash_before_promoted_journal_recovers(
    tmp_path: Path, monkeypatch, sample_rules
):
    _force_cross_filesystem(monkeypatch)
    base = tmp_path / "docs"
    base.mkdir()
    source = _write(base / "sat_journal.txt", "collegeboard practice")
    history = tmp_path / "history.json"
    journal = main._history_journal_path(history)
    real_write_journal = main._write_journal

    def fail_promoted_journal(journal_file, transaction):
        if transaction.get("phase") == "promoted":
            raise OSError("simulated crash before journal update")
        return real_write_journal(journal_file, transaction)

    monkeypatch.setattr(main, "_write_journal", fail_promoted_journal)
    assert _organize(base, history) == []
    assert source.exists()
    assert (base / "SAT" / "sat_journal.txt").exists()
    assert json.loads(journal.read_text(encoding="utf-8"))["phase"] == "copied"

    monkeypatch.setattr(main, "_write_journal", real_write_journal)
    assert _organize(base, history) == []
    assert not source.exists()
    assert not journal.exists()
    assert len(json.loads(history.read_text(encoding="utf-8"))) == 1


def test_cross_filesystem_undo_verifies_recorded_digest(
    tmp_path: Path, monkeypatch, sample_rules
):
    _force_cross_filesystem(monkeypatch)
    base = tmp_path / "docs"
    base.mkdir()
    content = "collegeboard practice"
    _write(base / "sat_digest.txt", content)
    history = tmp_path / "history.json"
    moves = _organize(base, history)
    moved = Path(moves[0]["dst"])
    original_stat = os.lstat(moved)

    # Same inode, same size, and restored mtime: identity matches but content differs.
    replacement = "X" * len(content)
    moved.write_text(replacement, encoding="utf-8")
    os.utime(moved, ns=(original_stat.st_atime_ns, original_stat.st_mtime_ns))

    main.undo(history_file=history)

    assert moved.read_text(encoding="utf-8") == replacement
    assert not (base / "sat_digest.txt").exists()
    assert len(json.loads(history.read_text(encoding="utf-8"))) == 1


def test_malformed_undo_journal_missing_history_entry_fails_closed(
    tmp_path: Path, capsys
):
    base = tmp_path / "docs"
    base.mkdir()
    moved = base / "SAT" / "sat_undo_probe.txt"
    moved.parent.mkdir(parents=True)
    moved.write_text("collegeboard practice", encoding="utf-8")
    original = base / "sat_undo_probe.txt"
    history = tmp_path / "history.json"
    entry = {
        "src": str(original),
        "dst": str(moved),
        "batch_id": "batch-1",
    }
    history.write_text(json.dumps([entry]), encoding="utf-8")

    # A promoted undo had already renamed the file back before the journal
    # update, but is missing the history_entry needed to commit the undo.
    moved_stat = os.lstat(moved)
    os.rename(moved, original)
    transaction = {
        "version": 1,
        "op": "undo",
        "move_id": "undo-probe",
        "phase": "promoted",
        "mode": "rename",
        "src": str(moved),
        "dst": str(original),
        "src_identity": safety.stat_identity(moved_stat),
        "placeholder": {"dev": 1, "ino": 1},
        "temp": None,
        "temp_reservation": None,
        "digest": None,
        "result_identity": safety.stat_identity(os.lstat(original)),
    }
    journal = main._history_journal_path(history)
    journal.write_text(json.dumps(transaction), encoding="utf-8")

    assert main.undo(history_file=history) is False
    out = capsys.readouterr().out
    assert "history_entry" in out
    assert journal.exists()
    assert original.exists()
    assert json.loads(history.read_text(encoding="utf-8")) == [entry]


def test_cross_filesystem_fsync_failure_after_promotion_keeps_journal_and_recovers(
    tmp_path: Path, monkeypatch, sample_rules
):
    _force_cross_filesystem(monkeypatch)
    base = tmp_path / "docs"
    base.mkdir()
    source = _write(base / "sat_fsync.txt", "collegeboard practice")
    history = tmp_path / "history.json"
    journal = main._history_journal_path(history)
    real_replace = os.replace
    real_fsync_directory = main.safety.fsync_directory
    state = {"promoted": False, "failed": False}

    def replace_spy(src, dst):
        result = real_replace(src, dst)
        if str(src).endswith(".part"):
            state["promoted"] = True
        return result

    def fail_fsync_after_promotion(directory):
        if (
            state["promoted"]
            and not state["failed"]
            and Path(directory) == base / "SAT"
        ):
            state["failed"] = True
            raise OSError("simulated fsync failure after promotion")
        return real_fsync_directory(directory)

    monkeypatch.setattr(main.os, "replace", replace_spy)
    monkeypatch.setattr(main.safety, "fsync_directory", fail_fsync_after_promotion)

    first_moves = _organize(base, history)
    moved = base / "SAT" / "sat_fsync.txt"
    assert first_moves == []
    assert state["failed"]
    assert source.exists()
    assert moved.exists()
    assert journal.exists()
    assert json.loads(journal.read_text(encoding="utf-8"))["phase"] == "copied"
    assert not history.exists()

    monkeypatch.setattr(main.safety, "fsync_directory", real_fsync_directory)
    assert _organize(base, history) == []
    assert not source.exists()
    assert moved.read_text(encoding="utf-8") == "collegeboard practice"
    assert not journal.exists()
    entries = json.loads(history.read_text(encoding="utf-8"))
    assert len(entries) == 1
    assert entries[0]["dst"] == str(moved)
