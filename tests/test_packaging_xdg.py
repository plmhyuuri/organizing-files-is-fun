import builtins
import json
import os
import stat
import tomllib
from pathlib import Path

import pytest

import fs_safety
import main
import ml_classifier
import extractor
from organizing_files_is_fun import paths
from organizing_files_is_fun import main as package_main
from organizing_files_is_fun import extractor as package_extractor
from organizing_files_is_fun import fs_safety as package_fs_safety
from organizing_files_is_fun import ml_classifier as package_ml_classifier


def _write(path: Path, content: str | bytes) -> Path:
    path.parent.mkdir(parents=True, exist_ok=True)
    if isinstance(content, bytes):
        path.write_bytes(content)
    else:
        path.write_text(content, encoding="utf-8")
    return path


@pytest.fixture()
def isolated_home(tmp_path: Path, monkeypatch):
    home = tmp_path / "home"
    home.mkdir()
    monkeypatch.setenv("HOME", str(home))
    monkeypatch.delenv("XDG_DATA_HOME", raising=False)
    return home


def test_default_paths_use_xdg_data_home(isolated_home: Path, monkeypatch, tmp_path: Path):
    assert paths.default_history_file() == (
        isolated_home / ".local" / "share" / "organizing_files_is_fun" / "history.json"
    )

    xdg = tmp_path / "xdg-data"
    monkeypatch.setenv("XDG_DATA_HOME", str(xdg))
    assert paths.default_history_file() == xdg / "organizing_files_is_fun" / "history.json"
    assert paths.default_rules_file() == xdg / "organizing_files_is_fun" / "rules.json"
    assert paths.default_model_path() == xdg / "organizing_files_is_fun" / "model.joblib"
    assert paths.default_docs_model_path() == xdg / "organizing_files_is_fun" / "docs_model.joblib"
    assert paths.default_state_lock_path() == xdg / "organizing_files_is_fun" / "file_sorter.lock"

    # Relative XDG_DATA_HOME values are ignored per the XDG base dir spec.
    monkeypatch.setenv("XDG_DATA_HOME", "relative/xdg")
    assert paths.default_history_file() == (
        isolated_home / ".local" / "share" / "organizing_files_is_fun" / "history.json"
    )


def test_xdg_data_home_ignores_tilde_prefixed_values(
    isolated_home: Path, monkeypatch
):
    expected = (
        isolated_home / ".local" / "share" / "organizing_files_is_fun" / "history.json"
    )
    for value in ("~/.xdg-data", "~", "~/relative"):
        monkeypatch.setenv("XDG_DATA_HOME", value)
        assert paths.default_history_file() == expected
        assert paths.xdg_data_home() == isolated_home / ".local" / "share"


def test_migration_conflicts_and_skips_are_recorded_in_marker_without_retry(
    isolated_home: Path, capsys
):
    legacy_dir = isolated_home / ".local" / "share"
    legacy_rules = _write(legacy_dir / "file_sorter_rules.json", '{"SAT":["old"]}')
    state = paths.state_dir()
    existing_rules = _write(state / "rules.json", '{"SAT":["new"]}')
    legacy_history = legacy_dir / "file_sorter_history.json"
    victim = _write(isolated_home / "victim.txt", "do not touch")
    legacy_history.symlink_to(victim)

    assert main._migrate_legacy_state() is True
    out = capsys.readouterr().out
    assert "will not be retried automatically" in out
    assert "manually" in out

    marker = paths.migration_marker_path()
    assert marker.exists()
    payload = json.loads(marker.read_text(encoding="utf-8"))
    assert str(legacy_rules) in payload["conflicts"]
    assert str(legacy_history) in payload["skipped"]
    assert payload["migrated"] == []
    assert legacy_rules.read_text(encoding="utf-8") == '{"SAT":["old"]}'
    assert existing_rules.read_text(encoding="utf-8") == '{"SAT":["new"]}'
    assert legacy_history.is_symlink()
    assert victim.read_text(encoding="utf-8") == "do not touch"

    # The marker makes the migration one-time; unresolved legacy files are not
    # retried automatically on later commands.
    capsys.readouterr()
    assert main._migrate_legacy_state() is True
    assert capsys.readouterr().out == ""
    assert legacy_rules.exists()
    assert legacy_history.is_symlink()
    assert existing_rules.read_text(encoding="utf-8") == '{"SAT":["new"]}'


def test_migrate_legacy_bundle_preserves_content_and_sidecars(isolated_home: Path):
    legacy_dir = isolated_home / ".local" / "share"
    legacy_history = _write(legacy_dir / "file_sorter_history.json", '[{"src":"/a","dst":"/b"}]')
    legacy_journal = _write(legacy_dir / "file_sorter_history.json.journal.json", '{"phase":"prepared"}')
    legacy_lock = _write(legacy_dir / "file_sorter_history.json.lock", "")
    legacy_backup = _write(legacy_dir / "file_sorter_history.json.20260101T000000000000Z-deadbeef.corrupt", "corrupt")
    legacy_invalid = _write(legacy_dir / "file_sorter_history.json.20260101T000000000000Z-deadbeef.invalid", "invalid")
    legacy_rules = _write(legacy_dir / "file_sorter_rules.json", '{"SAT":["collegeboard"]}')
    legacy_model = _write(legacy_dir / "file_sorter_model.joblib", b"model-bytes")
    legacy_docs = _write(legacy_dir / "file_sorter_docs_model.joblib", b"docs-model-bytes")
    legacy_state_lock = _write(legacy_dir / "file_sorter.lock", "")

    result = paths.migrate_legacy_state()

    assert not result.errors
    assert not result.conflicts
    assert not result.skipped
    assert result.marker_written

    state = isolated_home / ".local" / "share" / "organizing_files_is_fun"
    expected = {
        state / "history.json": b'[{"src":"/a","dst":"/b"}]',
        state / "history.json.journal.json": b'{"phase":"prepared"}',
        state / "history.json.lock": b"",
        state / "history.json.20260101T000000000000Z-deadbeef.corrupt": b"corrupt",
        state / "history.json.20260101T000000000000Z-deadbeef.invalid": b"invalid",
        state / "rules.json": b'{"SAT":["collegeboard"]}',
        state / "model.joblib": b"model-bytes",
        state / "docs_model.joblib": b"docs-model-bytes",
        state / "file_sorter.lock": b"",
    }
    for path, content in expected.items():
        assert path.read_bytes() == content
        assert stat.S_IMODE(path.stat().st_mode) == 0o600
    for legacy in (
        legacy_history,
        legacy_journal,
        legacy_lock,
        legacy_backup,
        legacy_invalid,
        legacy_rules,
        legacy_model,
        legacy_docs,
        legacy_state_lock,
    ):
        assert not legacy.exists()

    marker = paths.migration_marker_path()
    assert marker.exists()
    payload = json.loads(marker.read_text(encoding="utf-8"))
    assert payload["conflicts"] == []

    # Second run is a no-op via the marker.
    again = paths.migrate_legacy_state()
    assert again.already_migrated
    assert not again.migrated


def test_migration_noop_does_not_create_state_directory(isolated_home: Path):
    result = paths.migrate_legacy_state()

    assert result == paths.MigrationResult()
    assert not paths.state_dir().exists()


def test_migration_conflict_never_overwrites_history_or_attaches_legacy_journal(isolated_home: Path):
    legacy_dir = isolated_home / ".local" / "share"
    legacy_history = _write(legacy_dir / "file_sorter_history.json", "legacy history")
    legacy_journal = _write(legacy_dir / "file_sorter_history.json.journal.json", "legacy pending journal")
    legacy_rules = _write(legacy_dir / "file_sorter_rules.json", '{"SAT":["collegeboard"]}')

    state = paths.state_dir()
    new_journal = _write(state / "history.json.journal.json", "new journal")
    existing_history = _write(state / "history.json", "new history")

    result = paths.migrate_legacy_state()

    assert not result.errors
    assert legacy_history in result.conflicts
    assert existing_history.read_text(encoding="utf-8") == "new history"
    assert new_journal.read_text(encoding="utf-8") == "new journal"
    # The legacy history group is left entirely untouched, so its journal can
    # never be applied to a different history file.
    assert legacy_history.read_text(encoding="utf-8") == "legacy history"
    assert legacy_journal.read_text(encoding="utf-8") == "legacy pending journal"
    # Independent state still migrates when its own destination is free.
    migrated_rules = state / "rules.json"
    assert migrated_rules.read_text(encoding="utf-8") == '{"SAT":["collegeboard"]}'
    assert not legacy_rules.exists()


def test_migration_failure_rolls_back_group_and_leaves_marker_absent(
    isolated_home: Path, monkeypatch
):
    legacy_dir = isolated_home / ".local" / "share"
    legacy_history = _write(legacy_dir / "file_sorter_history.json", "legacy history")
    legacy_journal = _write(legacy_dir / "file_sorter_history.json.journal.json", "legacy journal")
    legacy_rules = _write(legacy_dir / "file_sorter_rules.json", "legacy rules")

    real_copy = main.safety.copy_file_verified
    calls = {"n": 0}

    def fail_second_copy(src, temp, identity):
        calls["n"] += 1
        if calls["n"] == 2:
            raise OSError("simulated copy failure")
        return real_copy(src, temp, identity)

    monkeypatch.setattr(main.safety, "copy_file_verified", fail_second_copy)
    result = paths.migrate_legacy_state()

    assert result.errors
    assert not result.marker_written
    assert legacy_history.read_text(encoding="utf-8") == "legacy history"
    assert legacy_journal.read_text(encoding="utf-8") == "legacy journal"
    assert legacy_rules.read_text(encoding="utf-8") == "legacy rules"
    assert not (paths.state_dir() / "history.json").exists()
    assert not (paths.state_dir() / "history.json.journal.json").exists()
    assert not list(paths.state_dir().glob(".*.migration-*.tmp"))
    assert not paths.migration_marker_path().exists()


def test_migration_source_delete_failure_keeps_verified_destination(
    isolated_home: Path, monkeypatch
):
    legacy_dir = isolated_home / ".local" / "share"
    legacy_history = _write(legacy_dir / "file_sorter_history.json", "important history")
    real_unlink = os.unlink

    def fail_source_unlink(path, *args, **kwargs):
        if Path(path) == legacy_history:
            raise OSError("simulated unlink failure")
        return real_unlink(path, *args, **kwargs)

    monkeypatch.setattr(paths.os, "unlink", fail_source_unlink)
    result = paths.migrate_legacy_state()

    assert result.errors
    assert paths.default_history_file().read_text(encoding="utf-8") == "important history"
    assert legacy_history.read_text(encoding="utf-8") == "important history"
    assert not paths.migration_marker_path().exists()


def test_migration_skips_legacy_symlink_without_touching_target(isolated_home: Path):
    legacy_dir = isolated_home / ".local" / "share"
    legacy_dir.mkdir(parents=True)
    victim = _write(isolated_home / "victim.txt", "do not touch")
    (legacy_dir / "file_sorter_history.json").symlink_to(victim)

    result = paths.migrate_legacy_state()

    assert not result.errors
    assert (legacy_dir / "file_sorter_history.json").is_symlink()
    assert victim.read_text(encoding="utf-8") == "do not touch"
    assert not paths.default_history_file().exists()


def test_dry_run_preview_does_not_migrate_legacy_state(
    isolated_home: Path, tmp_path: Path, capsys
):
    legacy_dir = isolated_home / ".local" / "share"
    legacy_rules = _write(legacy_dir / "file_sorter_rules.json", '{"SAT":["collegeboard"]}')
    base = tmp_path / "docs"
    base.mkdir()
    _write(base / "a_sat.txt", "collegeboard practice")

    main.main(["--target", str(base)])

    assert legacy_rules.exists()
    assert not paths.state_dir().exists()
    capsys.readouterr()


def test_real_cli_run_migrates_legacy_state_before_organizing(
    isolated_home: Path, tmp_path: Path, capsys
):
    legacy_dir = isolated_home / ".local" / "share"
    legacy_history = _write(legacy_dir / "file_sorter_history.json", "[]")
    legacy_rules = _write(legacy_dir / "file_sorter_rules.json", '{"SAT":["collegeboard"]}')
    base = tmp_path / "docs"
    base.mkdir()
    _write(base / "a_sat.txt", "collegeboard practice")

    main.main(["--run", "--target", str(base)])

    assert not legacy_history.exists()
    assert not legacy_rules.exists()
    assert paths.default_history_file().exists()
    assert paths.default_rules_file().exists()
    assert paths.migration_marker_path().exists()
    entries = json.loads(paths.default_history_file().read_text(encoding="utf-8"))
    assert len(entries) == 1
    assert Path(entries[0]["src"]) == (base / "a_sat.txt").resolve()
    # Paths in the migrated history point at the isolated HOME, not the real user home.
    assert str(isolated_home) in entries[0]["dst"]
    capsys.readouterr()


def test_parser_defaults_are_resolved_at_invocation_time(isolated_home: Path, monkeypatch, tmp_path: Path):
    xdg = tmp_path / "custom-xdg"
    monkeypatch.setenv("XDG_DATA_HOME", str(xdg))
    args = main._build_parser().parse_args([])
    state = xdg / "organizing_files_is_fun"
    assert args.history == state / "history.json"
    assert args.rules_file == state / "rules.json"
    assert args.model == state / "model.joblib"
    assert args.docs_model == state / "docs_model.joblib"
    assert args.target == isolated_home / "Downloads"
    assert args.documents_root == isolated_home / "Documents"


def test_pyproject_exposes_orgfile_entry_point_and_optional_pdf_dependency():
    project = tomllib.loads(Path("pyproject.toml").read_text(encoding="utf-8"))
    assert project["project"]["scripts"]["orgfile"] == "organizing_files_is_fun.main:main"
    assert project["project"]["optional-dependencies"]["pdf"] == ["pymupdf>=2.2"]
    assert not any("pymupdf" in dep for dep in project["project"]["dependencies"])
    assert "numpy>=1.24.1" in project["project"]["dependencies"]
    requirements = Path("requirements.txt").read_text(encoding="utf-8").splitlines()
    assert "numpy>=1.24.1" in requirements
    assert project["project"]["requires-python"] == ">=3.11"
    assert "Programming Language :: Python :: 3.11" in project["project"]["classifiers"]
    assert project["project"]["urls"]["Repository"] == (
        "https://github.com/plmhyuuri/organizing-files-is-fun"
    )


def test_pdf_extraction_reports_missing_optional_dependency(
    tmp_path: Path, monkeypatch, capsys
):
    filepath = _write(tmp_path / "paper.pdf", b"%PDF-1.4 not actually parsed")
    real_import = builtins.__import__

    def block_pymupdf(name, *args, **kwargs):
        if name == "pymupdf":
            raise ImportError("simulated missing optional dependency")
        return real_import(name, *args, **kwargs)

    monkeypatch.setattr(builtins, "__import__", block_pymupdf)
    text = extractor.extract_text(filepath)

    assert text == ""
    out = capsys.readouterr().out
    assert "optional" in out.lower()
    assert "pdf" in out.lower() or "pymupdf" in out.lower()
    assert "organizing-files-is-fun[pdf]" in out


def test_flat_module_compatibility_shims_alias_package_modules():
    assert main is package_main
    assert extractor is package_extractor
    assert fs_safety is package_fs_safety
    assert ml_classifier is package_ml_classifier
