"""One rule counts the checks: the manifest, numbers.json, the workflow figure and `bbp load` give one total."""

import json

import pandas as pd
import pytest

from bbp import figures, paper
from bbp.checks import CheckLog, check_totals, read_check_logs
from bbp.config import load_config
from bbp.load import collect
from bbp.publish import publish


def _log(data_dir, stage, n, warn=0):
    logs = data_dir / "logs"
    logs.mkdir(parents=True, exist_ok=True)
    checks = [{"name": f"{stage}_{i}", "passed": i >= warn, "severity": "warn" if i < warn else "error",
               "detail": "", "value": None} for i in range(n)]
    (logs / f"checks_{stage}.json").write_text(json.dumps({"stage": stage, "checks": checks}), encoding="utf-8")


@pytest.fixture
def cfg(tmp_path, monkeypatch):
    monkeypatch.setenv("BBP_DATA_DIR", str(tmp_path))
    monkeypatch.setenv("BBP_RAW_ROOT", str(tmp_path / "raw"))
    monkeypatch.setenv("BBP_GIT_COMMIT", "a" * 40)
    for stage, n in {"ingest": 5, "imports": 3, "monitor": 2, "second_crop": 4, "sanitation": 7,
                     "paper": 11, "figures": 13, "explore": 17, "landcover": 19}.items():
        _log(tmp_path, stage, n, warn=1)
    cfg = load_config(profile="paper")
    pd.DataFrame({"year": [2020], "spearman_rho": [0.9]}).to_parquet(cfg.out("processed", "rank_shift.parquet"))
    return cfg


def test_drawing_stages_are_never_read(cfg):
    logs = read_check_logs(cfg.data_dir / "logs")
    assert set(logs) == {"ingest", "imports", "monitor", "second_crop", "sanitation"}
    assert check_totals(logs) == {"paper": 14, "sanitation": 7, "all": 21}


def test_no_logs(tmp_path):
    assert read_check_logs(tmp_path / "none") == {}
    assert check_totals({}) == {"paper": 0, "sanitation": 0, "all": 0}


def test_four_outputs_give_the_same_total(cfg):
    ck = CheckLog("publish")
    rel = publish(cfg, ck)
    ck.write(cfg.data_dir / "logs" / "checks_publish.json")                # as cli._run_stage does
    expected = {"paper": 14 + len(ck.checks), "sanitation": 7, "all": 21 + len(ck.checks)}

    manifest = json.loads((rel / "manifest.json").read_text(encoding="utf-8"))
    assert manifest["check_totals"] == expected
    per_stage = {s: c["passed"] + len(c["failed"]) + len(c["warnings"]) for s, c in manifest["checks"].items()}
    assert sum(per_stage.values()) == expected["all"]

    val = paper.validation_numbers(cfg)
    assert val["check_totals"] == expected
    assert sum(c["total"] for c in val["checks"].values()) == expected["paper"]
    assert "sanitation" not in val["checks"]

    assert figures.workflow_check_totals(figures.check_counts(cfg))["total"] == expected["paper"]

    loaded = collect(cfg)["checks"]
    assert len(loaded) == expected["all"]
    assert (loaded["stage"] != "sanitation").sum() == expected["paper"]
    assert not set(loaded["stage"]) & {"paper", "figures", "explore", "landcover"}


def test_figure_prints_the_shared_total(cfg):
    import matplotlib.pyplot as plt

    data = type("D", (), {"facts": {}})()
    cv = figures.fig02_workflow(cfg, CheckLog("figures"), data)
    assert data.facts["fig3"]["checks_total"] == 14
    assert any("14 checks in this run" in t.get_text() for ax in cv.fig.axes for t in ax.texts)
    plt.close(cv.fig)
