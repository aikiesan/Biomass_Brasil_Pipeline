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
from bbp.checks import CheckFailed, CheckLog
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


# ---- what publish refuses, records and leaves behind ----------------------------------------------------------

@pytest.fixture
def pub(tmp_path, monkeypatch):
    """A configuration with one processed table, ready to publish into tmp_path/data."""
    monkeypatch.setenv("BBP_DATA_DIR", str(tmp_path / "data"))
    monkeypatch.setenv("BBP_RAW_ROOT", str(tmp_path / "raw"))
    monkeypatch.setenv("BBP_GIT_COMMIT", SHA)
    cfg = load_config()
    pd.DataFrame({"year": [2020], "spearman_rho": [0.9]}).to_parquet(cfg.out("processed", "rank_shift.parquet"))
    return cfg


def _stage_log(cfg, stage, *checks):
    ck = CheckLog(stage)
    for name, passed, severity in checks:
        ck.add(name, passed, severity=severity)
    ck.write(cfg.data_dir / "logs" / f"checks_{stage}.json")


def _release_dirs(cfg):
    return sorted(p.name for p in (cfg.data_dir / "release").iterdir() if p.is_dir())


def test_publish_refuses_a_failed_upstream_check(pub):
    _manifest(pub.data_dir, "f" * 40)                                      # the release before this one
    _stage_log(pub, "area", ("area_adds_up", False, "error"), ("area_note", False, "warn"))
    with pytest.raises(CheckFailed, match="area_adds_up"):
        publish(pub, CheckLog("publish"))
    assert _latest_manifest(pub)["git_commit"] == "f" * 40
    assert _release_dirs(pub) == []

    _stage_log(pub, "area", ("area_adds_up", True, "error"), ("area_note", False, "warn"))
    publish(pub, CheckLog("publish"))                                      # fixed: same day, and warnings pass
    assert _latest_manifest(pub)["git_commit"] == SHA


def test_publish_refuses_its_own_failed_check(pub):
    _manifest(pub.data_dir, "f" * 40)
    plants = pub.out("processed", "plants.parquet")
    row = {"plant_id": ["slau0001"], "family": ["slaughterhouse"], "source": ["mapa_sif"]}
    pd.DataFrame({**row, "name": ["A person"]}).to_parquet(plants)
    ck = CheckLog("publish")
    with pytest.raises(CheckFailed, match="release_sif_names_blank"):
        publish(pub, ck)
    assert [c.name for c in ck.failures] == ["release_sif_names_blank"]
    assert _latest_manifest(pub)["git_commit"] == "f" * 40
    assert _release_dirs(pub) == []

    pd.DataFrame({**row, "name": [None]}).to_parquet(plants)
    publish(pub, CheckLog("publish"))
    assert _latest_manifest(pub)["git_commit"] == SHA


def test_drawing_logs_do_not_block_publish(pub):
    _stage_log(pub, "figures", ("a_figure", False, "error"))
    rel = publish(pub, CheckLog("publish"))
    assert "figures" not in json.loads((rel / "manifest.json").read_text(encoding="utf-8"))["checks"]


def test_manifest_holds_this_runs_publish_checks(pub):
    _stage_log(pub, "publish", ("from_an_older_run", False, "error"))      # stale: must neither block nor appear
    ck = CheckLog("publish")
    rel = publish(pub, ck)
    entry = json.loads((rel / "manifest.json").read_text(encoding="utf-8"))["checks"]["publish"]
    assert entry["failed"] == []
    assert entry["passed"] == sum(c.passed for c in ck.checks)
    assert entry["warnings"] == [c.name for c in ck.checks if not c.passed]
    names = [c.name for c in ck.checks]
    assert len(names) == len(set(names)) and "stac_assets_resolve" in names


def test_stac_records_the_final_manifest(pub):
    import pystac

    from bbp.publish import sha256
    from bbp.stac import multihash_sha256

    rel = publish(pub, CheckLog("publish"))
    col = next(pystac.Catalog.from_file(str(rel / "catalog.json")).get_children())
    asset = col.assets["manifest"]
    assert asset.extra_fields["file:checksum"] == multihash_sha256(sha256(rel / "manifest.json"))
    assert asset.extra_fields["file:size"] == (rel / "manifest.json").stat().st_size
    assert Path(asset.get_absolute_href()).resolve() == (rel / "manifest.json").resolve()
    assert sha256(rel / "manifest.json") == sha256(pub.data_dir / "release" / "manifest.json")


def test_a_release_with_plants_credits_their_sources(pub):
    import pystac

    pd.DataFrame({"plant_id": ["biog0001"], "family": ["biogas"], "source": ["x"], "name": [None]}).to_parquet(
        pub.out("processed", "plants.parquet"))
    pd.DataFrame({"pair": ["a"]}).to_parquet(pub.out("processed", "reach_scale.parquet"))
    rel = publish(pub, CheckLog("publish"))
    credits = json.loads((rel / "manifest.json").read_text(encoding="utf-8"))["credits"]
    sources = {"ANP", "CIBiogás", "ANEEL", "MAPA"}
    assert sources <= set(credits)
    assert all("MapBiomas infrastructure layers" in credits[k] for k in sources - {"ANP"})
    assert "biodiesel plants (Painel Dinâmico), cut-off date not recorded" in credits["ANP"]
    assert "biomethane open data, cut-off 08/2026" in credits["ANP"]

    cat = pystac.Catalog.from_file(str(rel / "catalog.json"))
    given = {i.id: {p.description for p in i.common_metadata.providers or []} for i in cat.get_items(recursive=True)}
    want = {credits[k] for k in sources}
    assert want <= given["plants"] and want <= given["reach_scale"] and not given["rank_shift"]
    assert want <= {p.description for p in next(cat.get_children()).providers}


def test_a_release_without_plants_names_no_plant_source(pub):
    rel = publish(pub, CheckLog("publish"))
    assert not {"ANP", "CIBiogás", "ANEEL", "MAPA"} & set(
        json.loads((rel / "manifest.json").read_text(encoding="utf-8"))["credits"])


def test_manifest_and_catalogue_state_one_licence(pub):
    import pystac

    rel = publish(pub, CheckLog("publish"))
    licence = json.loads((rel / "manifest.json").read_text(encoding="utf-8"))["license"]
    col = next(pystac.Catalog.from_file(str(rel / "catalog.json")).get_children())
    assert licence["id"] == col.license == "CC-BY-NC-4.0"
    assert licence["url"] == col.get_single_link("license").href == "https://creativecommons.org/licenses/by-nc/4.0/"


@pytest.mark.parametrize("profile", [None, "paper"])
def test_no_input_path_names_a_private_partner(profile):
    """`publish` writes the configuration and every input path into the public manifest."""
    assert "serasa" not in json.dumps(load_config(profile=profile).raw, default=str).lower()


def test_a_failed_promotion_leaves_no_partial_manifest(pub, monkeypatch):
    def crash(*a, **k):
        raise PermissionError("held by another program")

    monkeypatch.setattr("bbp.publish._rename", crash)
    with pytest.raises(PermissionError):
        publish(pub, CheckLog("publish"))
    assert list((pub.data_dir / "release").iterdir()) == []


@pytest.mark.parametrize("where", ["bbp.publish._municipal_layer", "bbp.stac.write_catalog", "bbp.publish._promote"])
def test_a_crash_does_not_block_a_same_day_rerun(pub, monkeypatch, where):
    _manifest(pub.data_dir, "f" * 40)

    def crash(*a, **k):
        raise OSError("disk full")

    with monkeypatch.context() as m:
        m.setattr(where, crash)
        with pytest.raises(OSError, match="disk full"):
            publish(pub, CheckLog("publish"))
    assert _latest_manifest(pub)["git_commit"] == "f" * 40
    assert _release_dirs(pub) == []

    rel = publish(pub, CheckLog("publish"))
    assert _release_dirs(pub) == [rel.name]
    assert _latest_manifest(pub)["git_commit"] == SHA


def test_a_killed_run_does_not_block_a_same_day_rerun(pub, monkeypatch):
    """Killed between the folder and the current manifest: nothing could clean up. The folder is set aside, kept."""
    rel = publish(pub, CheckLog("publish"))
    (rel / "note.txt").write_text("kept", encoding="utf-8")
    _manifest(pub.data_dir, "f" * 40)                                      # as if it was never promoted
    monkeypatch.setenv("BBP_GIT_COMMIT", "1" * 40)
    again = publish(pub, CheckLog("publish"))
    assert again == rel and not (again / "note.txt").exists()
    assert _latest_manifest(pub)["git_commit"] == "1" * 40
    aside = [d for d in _release_dirs(pub) if d != rel.name]
    assert len(aside) == 1 and not aside[0].startswith("bbp_v")            # never taken for a release
    assert (pub.data_dir / "release" / aside[0] / "note.txt").read_text(encoding="utf-8") == "kept"
