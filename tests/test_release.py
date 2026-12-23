"""The current release: publish writes data/release/manifest.json, and a dirty or different commit is refused by
the production load and by the Monitor capture (no source data, no database)."""

import datetime as dt
import importlib.util
import json
import subprocess
import sys
from pathlib import Path

import pandas as pd
import pytest

import bbp.load
from bbp import cli
from bbp.checks import CheckLog
from bbp.config import load_config
from bbp.figstyle import release_tag
from bbp.load import _latest_manifest
from bbp.publish import publish
from bbp.release import production_problems, same_commit

SHA = "abcdef1234567890abcdef1234567890abcdef12"
PROD = "postgresql://u:secret@localhost:5434/cp2b_maps"        # an SSH tunnel: not a local target
SCRIPT = Path(__file__).resolve().parents[1] / "scripts" / "capture_monitor.py"


def _git(repo, *args):
    out = subprocess.run(["git", "-c", "user.name=t", "-c", "user.email=t@example.org", "-c", "commit.gpgsign=false",
                          *args], cwd=repo, capture_output=True, text=True, check=True)
    return out.stdout.strip()


def _manifest(data_dir, commit):
    (data_dir / "release").mkdir(parents=True, exist_ok=True)
    (data_dir / "release" / "manifest.json").write_text(json.dumps({"version": "1", "git_commit": commit}),
                                                        encoding="utf-8")


@pytest.fixture
def repo(tmp_path, monkeypatch):
    """A clean checkout with one commit, and a data folder outside it."""
    monkeypatch.delenv("BBP_GIT_COMMIT", raising=False)
    r = tmp_path / "repo"
    r.mkdir()
    try:
        _git(r, "init", "-q")
    except FileNotFoundError:
        pytest.skip("no git executable")
    (r / "a.txt").write_text("1", encoding="utf-8")
    _git(r, "add", "a.txt")
    _git(r, "commit", "-q", "--no-verify", "-m", "one")
    return r


def test_publish_writes_the_current_manifest(tmp_path, monkeypatch):
    monkeypatch.setenv("BBP_DATA_DIR", str(tmp_path / "data"))
    monkeypatch.setenv("BBP_RAW_ROOT", str(tmp_path / "raw"))
    monkeypatch.setenv("BBP_GIT_COMMIT", SHA)
    cfg = load_config()
    pd.DataFrame({"year": [2020], "spearman_rho": [0.9]}).to_parquet(cfg.out("processed", "rank_shift.parquet"))
    rel = publish(cfg, CheckLog("publish"))
    current = tmp_path / "data" / "release" / "manifest.json"
    orig_manifest = (rel / "manifest.json").read_bytes()
    assert current.read_bytes() == orig_manifest
    assert not list(current.parent.glob("*.tmp"))
    assert _latest_manifest(cfg)["git_commit"] == SHA

    monkeypatch.setenv("BBP_GIT_COMMIT", "1" * 40)              # same-day rerun must be refused
    with pytest.raises(FileExistsError, match="will not be overwritten"):
        publish(cfg, CheckLog("publish"))
    assert (rel / "manifest.json").read_bytes() == orig_manifest
    assert current.read_bytes() == orig_manifest
    assert _latest_manifest(cfg)["git_commit"] == SHA


def test_publish_new_date_updates_current_manifest(tmp_path, monkeypatch):
    class _DateDay1(dt.date):
        @classmethod
        def today(cls):
            return cls(2026, 12, 23)

    class _DateDay2(dt.date):
        @classmethod
        def today(cls):
            return cls(2026, 12, 24)

    monkeypatch.setenv("BBP_DATA_DIR", str(tmp_path / "data"))
    monkeypatch.setenv("BBP_RAW_ROOT", str(tmp_path / "raw"))
    monkeypatch.setenv("BBP_GIT_COMMIT", SHA)
    cfg = load_config()
    pd.DataFrame({"year": [2020], "spearman_rho": [0.9]}).to_parquet(cfg.out("processed", "rank_shift.parquet"))

    monkeypatch.setattr(bbp.publish.dt, "date", _DateDay1)
    rel1 = publish(cfg, CheckLog("publish"))
    orig_manifest = (rel1 / "manifest.json").read_bytes()

    monkeypatch.setenv("BBP_GIT_COMMIT", "1" * 40)
    monkeypatch.setattr(bbp.publish.dt, "date", _DateDay2)
    rel2 = publish(cfg, CheckLog("publish"))

    assert rel1 != rel2 and rel1.exists() and rel2.exists()
    assert (rel1 / "manifest.json").read_bytes() == orig_manifest
    assert _latest_manifest(cfg)["git_commit"] == "1" * 40


def test_same_commit_needs_two_clean_hashes():
    assert same_commit(SHA, SHA[:7]) and same_commit(SHA[:12], SHA)
    for other in (None, "", "abc", "1234567", SHA + "-dirty"):
        assert not same_commit(SHA, other)


def test_release_tag_keeps_dirty(tmp_path):
    _manifest(tmp_path, SHA + "-dirty")
    assert "abcdef123456-dirty" in release_tag(tmp_path)


def test_production_needs_one_clean_commit(tmp_path, repo, monkeypatch):
    data = tmp_path / "data"
    head = _git(repo, "rev-parse", "HEAD")
    assert "not found" in " ".join(production_problems(repo, data))
    _manifest(data, head)
    assert production_problems(repo, data) == []
    _manifest(data, None)
    assert "no git_commit" in " ".join(production_problems(repo, data))
    _manifest(data, head + "-dirty")
    assert "published from a tree with uncommitted changes" in " ".join(production_problems(repo, data))
    _manifest(data, SHA)
    assert "is checked out" in " ".join(production_problems(repo, data))

    _manifest(data, head)
    monkeypatch.setenv("BBP_GIT_COMMIT", SHA)                   # would be recorded instead of the real commit
    assert "BBP_GIT_COMMIT" in " ".join(production_problems(repo, data))
    monkeypatch.delenv("BBP_GIT_COMMIT")
    (repo / "new.txt").write_text("x", encoding="utf-8")        # an untracked file is enough
    assert "uncommitted or untracked" in " ".join(production_problems(repo, data))


def test_production_refused_when_git_cannot_check(tmp_path, monkeypatch):
    def no_git(*a, **k):
        raise FileNotFoundError("git")

    monkeypatch.setattr(subprocess, "run", no_git)
    _manifest(tmp_path, SHA)
    assert "git cannot check" in " ".join(production_problems(tmp_path, tmp_path))


@pytest.mark.parametrize("args, clean, code, loads", [
    (["--target", "prod", "--yes"], False, 2, 0),
    (["--target", "local", "--yes"], False, 2, 0),              # any address that is not local is guarded
    (["--target", "prod", "--dry-run"], False, 0, 1),           # reported, nothing written
    (["--target", "prod", "--yes"], True, 0, 1),
    (["--target", "prod"], True, 2, 0),                         # --yes is still required
])
def test_load_command_guard(tmp_path, monkeypatch, args, clean, code, loads):
    calls = []
    monkeypatch.setenv("BBP_DATA_DIR", str(tmp_path))
    monkeypatch.setattr(bbp.load, "load", lambda *a, **k: calls.append(k))
    monkeypatch.setattr("bbp.release.production_problems", lambda *a: [] if clean else ["dirty"])
    assert cli.main(["load", "--url", PROD, *args]) == code
    assert len(calls) == loads


def test_local_load_is_not_guarded(tmp_path, monkeypatch):
    calls = []
    monkeypatch.setenv("BBP_DATA_DIR", str(tmp_path))
    monkeypatch.setattr(bbp.load, "load", lambda *a, **k: calls.append(k))
    assert cli.main(["load", "--url", "postgresql://u:x@localhost:5433/cp2b_maps"]) == 0 and calls


@pytest.fixture
def capture():
    if not SCRIPT.exists():
        pytest.skip("scripts/ is not in the Docker image")
    spec = importlib.util.spec_from_file_location("capture_monitor", SCRIPT)
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


def test_capture_matches_the_shown_commit(capture, capsys):
    assert capture.shown_commit(f"Release 3\nCommit {SHA}\n", SHA) == SHA
    assert capture.shown_commit("Commit abcdef1", SHA) == "abcdef1"
    for text, why in ((f"Commit {SHA}-dirty", "uncommitted changes"), ("Commit 1234567", "not the local release"),
                      ("no commit", "no commit shown")):
        with pytest.raises(SystemExit):
            capture.shown_commit(text, SHA)
        assert why in capsys.readouterr().err


@pytest.mark.parametrize("commit, why", [(SHA + "-dirty", "uncommitted changes"), (None, "no git_commit")])
def test_capture_refuses_before_opening_a_browser(capture, tmp_path, monkeypatch, capsys, commit, why):
    _manifest(tmp_path, commit)
    monkeypatch.setenv("BBP_DATA_DIR", str(tmp_path))
    monkeypatch.setitem(sys.modules, "playwright.sync_api", None)     # importing it would raise ImportError
    monkeypatch.setattr(sys, "argv", ["capture_monitor.py", "--base-url", "https://example.org"])
    with pytest.raises(SystemExit):
        capture.main()
    assert why in capsys.readouterr().err
    assert not (tmp_path / "paper").exists()
