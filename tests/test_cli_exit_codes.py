"""Every command that records checks returns a non-zero code when an error check fails, and closes its log file."""

import logging

import pytest

from bbp import cli, pipeline


@pytest.fixture(autouse=True)
def data_dir(tmp_path, monkeypatch):
    monkeypatch.setenv("BBP_DATA_DIR", str(tmp_path))
    monkeypatch.setenv("BBP_RAW_ROOT", str(tmp_path / "raw"))
    return tmp_path


def _stage(passed, severity="error"):
    def func(cfg, ck, **kw):
        ck.add("a_check", passed, severity=severity)
    return func


@pytest.mark.parametrize("passed, severity, code", [(False, "error", 1), (True, "error", 0), (False, "warn", 0)])
def test_second_crop_returns_the_result_of_its_checks(monkeypatch, passed, severity, code):
    monkeypatch.setattr(pipeline, "stage_second_crop", _stage(passed, severity))
    assert cli.main(["second-crop"]) == code


@pytest.mark.parametrize("args", [
    ["figures"], ["paper"], ["landcover"], ["plants"], ["reach"], ["scale"], ["demo"], ["explore"],
    ["import-tables"], ["border-share"], ["run", "area", "--keep-going"],
], ids=lambda a: a[0])
@pytest.mark.parametrize("ok", [True, False])
def test_every_checked_command_reports_a_failed_check(monkeypatch, args, ok):
    monkeypatch.setattr(cli, "_run_stage", lambda *a, **k: ok)
    assert cli.main(args) == (0 if ok else 1)


def test_keep_going_still_runs_the_later_stages(monkeypatch):
    ran = []
    monkeypatch.setattr(cli, "_run_stage", lambda name, *a, **k: ran.append(name) or name != "area")
    assert cli.main(["run", "area", "reconcile", "--keep-going"]) == 1
    assert ran == ["area", "reconcile"]


@pytest.mark.parametrize("crash", [False, True])
def test_main_closes_its_log_file(monkeypatch, data_dir, crash):
    seen = []

    def func(cfg, ck, **kw):
        seen.extend(h for h in logging.getLogger("bbp").handlers if isinstance(h, logging.FileHandler))
        if crash:
            raise RuntimeError("stopped")

    monkeypatch.setattr(pipeline, "stage_second_crop", func)
    if crash:
        with pytest.raises(RuntimeError, match="stopped"):
            cli.main(["second-crop"])
    else:
        assert cli.main(["second-crop"]) == 0
    assert len(seen) == 1 and seen[0].stream is None                       # closed: Windows can delete the file
    assert seen[0] not in logging.getLogger("bbp").handlers
    for p in (data_dir / "logs").glob("bbp_*.log"):
        p.unlink()
