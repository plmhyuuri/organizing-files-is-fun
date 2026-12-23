import json
import os
import subprocess
import sys
from pathlib import Path

import pytest

import main
from organizing_files_is_fun import __version__, paths
from organizing_files_is_fun import rules as rules_module


@pytest.fixture()
def isolated_home(tmp_path: Path, monkeypatch):
    home = tmp_path / "home"
    home.mkdir()
    monkeypatch.setenv("HOME", str(home))
    monkeypatch.delenv("XDG_DATA_HOME", raising=False)
    for label in ("Documents", "Pictures", "Videos", "Audios", "Archives"):
        monkeypatch.setitem(main.CATEGORY_DESTINATIONS, label, home / label)
    return home


def _write(path: Path, content: str | bytes) -> Path:
    path.parent.mkdir(parents=True, exist_ok=True)
    if isinstance(content, bytes):
        path.write_bytes(content)
    else:
        path.write_text(content, encoding="utf-8")
    return path


def test_rules_module_validation_and_round_trip(tmp_path: Path):
    assert rules_module.is_safe_category_label("School/Geography")
    assert not rules_module.is_safe_category_label("../outside")
    assert not rules_module.is_safe_category_label(".hidden")
    assert not rules_module.is_safe_category_label("School//Geography")

    cleaned = rules_module.validate_rules(
        {" SAT ": [" college board ", "college board", "practice"]}
    )
    assert cleaned == {"SAT": ["college board", "practice"]}
    with pytest.raises(ValueError, match="reserved"):
        rules_module.validate_rules({"Others": ["misc"]})
    with pytest.raises(ValueError, match="invalid"):
        rules_module.validate_rules({"../outside": ["misc"]})

    rules_path = tmp_path / "rules.json"
    rules_module.save_rules({"School/Geography": ["geography", "địa lý"]}, rules_path)
    assert rules_module.load_rules(rules_path) == {
        "School/Geography": ["geography", "địa lý"]
    }
    assert rules_path.stat().st_mode & 0o777 == 0o600
    assert main.normalize_name is rules_module.normalize_name


def test_cli_rejects_conflicting_action_flags(capsys):
    with pytest.raises(SystemExit) as exc:
        main.main(["--run", "--undo"])
    assert exc.value.code == 2
    assert "not allowed with" in capsys.readouterr().err


@pytest.mark.parametrize(
    "argv",
    [
        ["--all-batches"],
        ["--batch-id", "batch-1"],
        ["--undo", "--all-batches", "--batch-id", "batch-1"],
        ["--docs-max-chars", "0"],
    ],
)
def test_cli_rejects_invalid_option_combinations(argv, capsys):
    with pytest.raises(SystemExit) as exc:
        main.main(argv)
    assert exc.value.code == 2
    assert capsys.readouterr().err


def test_cli_version_prints_package_version(capsys):
    with pytest.raises(SystemExit) as exc:
        main.main(["--version"])
    assert exc.value.code == 0
    assert __version__ in capsys.readouterr().out


def test_show_rules_invalid_json_returns_nonzero(isolated_home, tmp_path, capsys):
    rules_path = _write(tmp_path / "rules.json", "{not valid json")

    code = main.main(["--show-rules", "--rules-file", str(rules_path)])

    assert code == 1
    assert "[ERROR]" in capsys.readouterr().out


def test_train_insufficient_data_returns_nonzero(isolated_home, tmp_path, capsys):
    target = tmp_path / "train"
    target.mkdir()
    model = tmp_path / "model.joblib"

    code = main.main(["--train", "--target", str(target), "--model", str(model)])

    assert code == 1
    assert not model.exists()
    assert "[ERROR]" in capsys.readouterr().out


def test_evaluate_insufficient_data_returns_nonzero(isolated_home, tmp_path, capsys):
    target = tmp_path / "eval"
    _write(target / "Only" / "one.txt", "single sample")
    model = tmp_path / "model.joblib"

    code = main.main(["--evaluate", "--target", str(target), "--model", str(model)])

    assert code == 1
    assert "Not enough data" in capsys.readouterr().out


def test_organize_missing_target_returns_nonzero(isolated_home, tmp_path, capsys):
    code = main.main(["--target", str(tmp_path / "missing")])

    assert code == 1
    assert "[ERROR]" in capsys.readouterr().out


def test_dry_run_success_returns_zero_without_side_effects(isolated_home, tmp_path, capsys):
    target = tmp_path / "docs"
    _write(target / "notes.txt", "some readable notes")
    history = tmp_path / "history.json"
    rules = tmp_path / "rules.json"

    code = main.main(
        [
            "--target",
            str(target),
            "--history",
            str(history),
            "--rules-file",
            str(rules),
            "--documents-root",
            str(isolated_home / "Documents"),
        ]
    )

    assert code == 0
    assert not history.exists()
    assert not rules.exists()
    assert not (target / ".file_sorter.lock").exists()
    assert "[DRY RUN]" in capsys.readouterr().out


def test_undo_missing_batch_returns_nonzero_without_rewriting(
    isolated_home, tmp_path, capsys
):
    history = tmp_path / "history.json"
    original = json.dumps(
        [
            {
                "src": str(tmp_path / "orig.txt"),
                "dst": str(tmp_path / "moved.txt"),
                "batch_id": "existing-batch",
            }
        ]
    )
    _write(history, original)

    code = main.main(
        ["--undo", "--batch-id", "missing-batch", "--history", str(history)]
    )

    assert code == 1
    assert history.read_text(encoding="utf-8") == original
    assert "Batch not found" in capsys.readouterr().out


def test_undo_success_returns_zero(isolated_home, tmp_path, capsys):
    original = tmp_path / "orig.txt"
    moved = tmp_path / "moved" / "orig.txt"
    _write(moved, "restore me")
    history = tmp_path / "history.json"
    _write(
        history,
        json.dumps(
            [
                {
                    "src": str(original),
                    "dst": str(moved),
                    "batch_id": "batch-1",
                }
            ]
        ),
    )

    code = main.main(["--undo", "--history", str(history)])

    assert code == 0
    assert original.read_text(encoding="utf-8") == "restore me"
    assert not moved.exists()
    assert json.loads(history.read_text(encoding="utf-8")) == []
    assert "[RESTORED]" in capsys.readouterr().out


def test_undo_partial_failure_returns_nonzero(isolated_home, tmp_path, capsys):
    history = tmp_path / "history.json"
    _write(
        history,
        json.dumps(
            [
                {
                    "src": str(tmp_path / "missing-source.txt"),
                    "dst": str(tmp_path / "missing-destination.txt"),
                    "batch_id": "batch-1",
                }
            ]
        ),
    )

    code = main.main(["--undo", "--history", str(history)])

    assert code == 1
    assert "Partial undo" in capsys.readouterr().out
    assert len(json.loads(history.read_text(encoding="utf-8"))) == 1


def test_malformed_journal_fails_closed_without_crashing(
    isolated_home, tmp_path, capsys
):
    target = tmp_path / "target"
    source = _write(target / "notes.txt", "important content")
    history = tmp_path / "history.json"
    journal = main._history_journal_path(history)
    _write(
        journal,
        json.dumps(
            {
                "version": 1,
                "op": "move",
                "move_id": "broken-move",
                "phase": "prepared",
                "mode": "rename",
                "src": str(source),
                # Deliberately missing batch_id/timestamp to simulate corruption.
                "dst": str(target / "Documents" / "notes.txt"),
                "src_identity": main.safety.stat_identity(os.lstat(source)),
                "placeholder": {"dev": 1, "ino": 2},
            }
        ),
    )

    code = main.main(
        [
            "--run",
            "--target",
            str(target),
            "--history",
            str(history),
            "--model",
            str(tmp_path / "model.joblib"),
            "--rules-file",
            str(tmp_path / "rules.json"),
            "--documents-root",
            str(isolated_home / "Documents"),
            "--docs-model",
            str(tmp_path / "docs_model.joblib"),
        ]
    )

    assert code == 1
    assert source.read_text(encoding="utf-8") == "important content"
    assert journal.exists()
    out = capsys.readouterr().out
    assert "[ERROR]" in out
    assert "Traceback" not in out


def test_migration_marker_prevents_remigration(isolated_home):
    legacy_dir = isolated_home / ".local" / "share"
    legacy_rules = _write(legacy_dir / "file_sorter_rules.json", '{"SAT":["old"]}')

    first = paths.migrate_legacy_state()
    assert first.marker_written
    assert paths.default_rules_file().read_text(encoding="utf-8") == '{"SAT":["old"]}'

    # Even if an old file reappears later, the one-time marker prevents a second
    # migration from replacing or shadowing the XDG state.
    _write(legacy_rules, '{"SAT":["new"]}')
    second = paths.migrate_legacy_state()

    assert second.already_migrated
    assert not second.migrated
    assert legacy_rules.read_text(encoding="utf-8") == '{"SAT":["new"]}'
    assert paths.default_rules_file().read_text(encoding="utf-8") == '{"SAT":["old"]}'


def test_setup_rules_rejects_unsafe_category_before_prompting_keywords(
    isolated_home, tmp_path, monkeypatch, capsys
):
    rules_path = tmp_path / "rules.json"
    answers = iter(["y", "1", "../escape", "6"])
    monkeypatch.setattr("builtins.input", lambda prompt="": next(answers))

    result = main.setup_rules(rules_path)

    assert result == {}
    out = capsys.readouterr().out
    assert "Invalid category" in out
    assert not rules_path.exists()


def test_entry_points_propagate_nonzero_exit_status(isolated_home, tmp_path):
    env = os.environ.copy()
    env["HOME"] = str(isolated_home)
    env.pop("XDG_DATA_HOME", None)
    env["PYTHONDONTWRITEBYTECODE"] = "1"
    root = Path(__file__).resolve().parent.parent

    compat = subprocess.run(
        [sys.executable, str(root / "main.py"), "--target", str(tmp_path / "missing")],
        cwd=root,
        env=env,
        capture_output=True,
        text=True,
    )
    assert compat.returncode == 1
    assert "[ERROR]" in compat.stdout

    module_cli = subprocess.run(
        [sys.executable, "-m", "organizing_files_is_fun", "--version"],
        cwd=root,
        env=env,
        capture_output=True,
        text=True,
    )
    assert module_cli.returncode == 0
    assert __version__ in module_cli.stdout


def test_setup_rules_eof_cancels_cleanly(isolated_home, tmp_path, monkeypatch, capsys):
    rules_path = tmp_path / "rules.json"
    calls = {"n": 0}

    def closed_input(prompt=""):
        calls["n"] += 1
        if calls["n"] == 1:
            return "y"
        raise EOFError

    monkeypatch.setattr("builtins.input", closed_input)

    code = main.main(["--setup-rules", "--rules-file", str(rules_path)])

    assert code == 0
    assert calls["n"] == 2
    out = capsys.readouterr().out
    assert "cancelled" in out.lower()
    assert "Invalid option" not in out
    assert not rules_path.exists()


@pytest.mark.skipif(
    hasattr(os, "geteuid") and os.geteuid() == 0,
    reason="root ignores directory read permission changes",
)
def test_unreadable_target_returns_error_without_traceback(
    isolated_home, tmp_path, capsys
):
    target = tmp_path / "locked"
    target.mkdir()
    _write(target / "notes.txt", "some notes")
    history = tmp_path / "history.json"
    rules = tmp_path / "rules.json"
    model = tmp_path / "model.joblib"
    docs_model = tmp_path / "docs_model.joblib"

    os.chmod(target, 0)
    try:
        moves = main.organize(
            dry_run=True,
            target_dir=target,
            history_file=history,
            model_path=model,
            rules_file=rules,
            docs_model_path=docs_model,
        )
        code = main.main(
            [
                "--target",
                str(target),
                "--history",
                str(history),
                "--rules-file",
                str(rules),
                "--model",
                str(model),
                "--documents-root",
                str(isolated_home / "Documents"),
                "--docs-model",
                str(docs_model),
            ]
        )
    finally:
        os.chmod(target, 0o700)

    captured = capsys.readouterr()
    assert moves == []
    assert code == 1
    assert "[ERROR]" in captured.out
    assert "Could not read target directory" in captured.out
    assert "Traceback" not in captured.err
    assert not history.exists()


def test_undo_corrupt_history_is_recoverable_and_returns_zero(
    isolated_home, tmp_path, capsys
):
    history = _write(tmp_path / "history.json", "{not json")

    code = main.main(["--undo", "--history", str(history)])

    assert code == 0
    out = capsys.readouterr().out
    assert "invalid JSON" in out
    assert "Nothing to undo" in out
    assert list(tmp_path.glob("history.json.*.corrupt"))


def test_undo_history_read_failure_returns_one(isolated_home, tmp_path, capsys):
    history = tmp_path / "history.json"
    history.mkdir()

    code = main.main(["--undo", "--history", str(history)])

    assert code == 1
    assert "Could not read undo log" in capsys.readouterr().out


def test_undo_corrupt_history_backup_failure_returns_one(
    isolated_home, tmp_path, monkeypatch, capsys
):
    history = _write(tmp_path / "history.json", "{not json")

    def fail_backup(*args, **kwargs):
        raise OSError("simulated disk full")

    monkeypatch.setattr(main.safety, "write_exclusive_bytes", fail_backup)

    code = main.main(["--undo", "--history", str(history)])

    assert code == 1
    out = capsys.readouterr().out
    assert "could not be backed up safely" in out
    assert history.read_text(encoding="utf-8") == "{not json"
    assert not list(tmp_path.glob("history.json.*.corrupt"))
