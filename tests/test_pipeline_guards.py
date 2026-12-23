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


def test_stage_ingest_missing_irrigation_warns_and_skips(tmp_path, monkeypatch):
    monkeypatch.setenv("BBP_DATA_DIR", str(tmp_path / "data"))
    monkeypatch.setenv("BBP_RAW_ROOT", str(tmp_path / "raw"))
    cfg = load_config()
    cfg.raw["years"] = {"start": 2024, "end": 2024}
    cfg.raw["inputs"]["mapbiomas_irrigation_xlsx"] = "missing_irrigation.xlsx"
    cfg.raw["inputs"].pop("landsat_valid_obs_dir", None)
    cfg.raw["sidra"] = {}
    cfg.crops = {
        "soybean": {"mapbiomas_class": [39], "pam_table": 5457, "pam_product": "Soja (em grão)"},
    }
    cfg.raw["mapbiomas"]["expected_labels"] = {39: "Soybean"}

    # Cached minimal mesh, MapBiomas coverage, and PAM outputs so stage_ingest exercises the irrigation branch
    pd.DataFrame(
        {"geocode": [1100015], "is_municipality": [True], "area_km2_ibge": [10.0]}
    ).to_parquet(cfg.out("interim", "municipalities.parquet"), index=False)
    cfg.out("interim", "municipalities_geom.parquet").write_bytes(b"cached")
    pd.DataFrame(
        {"geocode": [1100015], "year": [2024], "class_id": [39], "class_label": ["3.2.1.1. Soybean"], "area_ha": [1000.0]}
    ).to_parquet(cfg.out("interim", "mapbiomas_coverage_municipal.parquet"), index=False)
    legend = cfg.input_path("mapbiomas_legend_csv")
    legend.parent.mkdir(parents=True, exist_ok=True)
    legend.write_text("class_id,label\n39,Soybean\n", encoding="utf-8")
    pd.DataFrame(
        {
            "table": [5457],
            "geocode": [1100015],
            "year": [2024],
            "crop": ["soybean"],
            "product": ["Soja (em grão)"],
            "variable": ["area_planted_ha"],
            "value": [1000.0],
            "flag": ["ok"],
            "preliminary": [False],
        }
    ).to_parquet(cfg.out("interim", "pam.parquet"), index=False)

    # Bypass table-level SIDRA ingestion check and stale-check against non-existent raw files
    monkeypatch.setattr(pipeline, "_ingest_sidra_table", lambda *a, **k: None)
    monkeypatch.setattr(pipeline, "_is_fresh", lambda *a, **k: True)
    from bbp.ingest import mapbiomas as mb_mod

    monkeypatch.setattr(mb_mod, "read_legend", lambda p: pd.DataFrame({"class_id": [39], "label": ["Soybean"]}))
    cfg.raw["sidra"] = {5457: {"survey": "PAM", "files": []}, 839: {"survey": "PAM", "files": []}}

    ck = CheckLog("ingest")
    pipeline.stage_ingest(cfg, ck, force=False)
    irr_check = next(c for c in ck.checks if c.name == "mapbiomas_irrigation_file_exists")
    assert irr_check.passed is False
    assert irr_check.severity == "warn"
    assert "missing:" in irr_check.detail
    # Only mesh_municipality_count fails on the 1-row synthetic fixture; irrigation itself never errors
    assert [c.name for c in ck.failures] == ["mesh_municipality_count"]

