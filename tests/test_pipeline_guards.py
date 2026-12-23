"""Guard tests for stage_area reporting and optional ingest inputs (synthetic data only)."""

from __future__ import annotations

import pandas as pd

from bbp import pipeline
from bbp.checks import CheckLog
from bbp.config import load_config


def _setup_area_inputs(tmp_path, monkeypatch, with_second_crop: bool):
    monkeypatch.setenv("BBP_DATA_DIR", str(tmp_path / "data"))
    monkeypatch.setenv("BBP_RAW_ROOT", str(tmp_path / "raw"))
    cfg = load_config()
    cfg.raw["years"] = {"start": 2024, "end": 2024}
    cfg.crops = {
        "corn_2nd": {
            "mapbiomas_second_crop": "corn_2nd",
            "pam_table": 839,
            "pam_product": "Milho (em grão) - 2ª safra",
        },
        "cotton": {
            "mapbiomas_class": [62],
            "mapbiomas_second_crop": "cotton_2nd",
            "pam_table": 1612,
            "pam_product": "Algodão herbáceo (em caroço)",
        },
    }
    pd.DataFrame({"geocode": [1100015]}).to_parquet(cfg.out("processed", "municipality_attributes.parquet"), index=False)
    pd.DataFrame(
        {"geocode": [1100015], "year": [2024], "class_id": [62], "area_ha": [100.0]}
    ).to_parquet(cfg.out("interim", "mapbiomas_coverage_municipal.parquet"), index=False)
    pd.DataFrame(
        {
            "table": [839, 1612],
            "geocode": [1100015, 1100015],
            "year": [2024, 2024],
            "product": ["Milho (em grão) - 2ª safra", "Algodão herbáceo (em caroço)"],
            "variable": ["area_planted_ha", "area_planted_ha"],
            "value": [50.0, 120.0],
            "flag": ["ok", "ok"],
            "preliminary": [False, False],
        }
    ).to_parquet(cfg.out("interim", "pam.parquet"), index=False)
    if with_second_crop:
        pd.DataFrame(
            {
                "geocode": [1100015, 1100015],
                "year": [2024, 2024],
                "class": ["corn_2nd", "cotton_2nd"],
                "area_ha": [45.0, 20.0],
            }
        ).to_parquet(cfg.out("interim", "second_crop_municipal.parquet"), index=False)
    return cfg


def test_stage_area_second_crop_available_reports_row_count(tmp_path, monkeypatch):
    cfg = _setup_area_inputs(tmp_path, monkeypatch, with_second_crop=True)
    ck = CheckLog("area")
    pipeline.stage_area(cfg, ck)
    check = next(c for c in ck.checks if c.name == "area_second_crop_available")
    assert check.passed is True
    assert "2 rows" in check.detail
    assert "empty" not in check.detail


def test_stage_area_second_crop_missing_warns(tmp_path, monkeypatch):
    cfg = _setup_area_inputs(tmp_path, monkeypatch, with_second_crop=False)
    ck = CheckLog("area")
    pipeline.stage_area(cfg, ck)
    check = next(c for c in ck.checks if c.name == "area_second_crop_available")
    assert check.passed is False
    assert check.severity == "warn"
    assert "empty" in check.detail
