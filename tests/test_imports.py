"""bbp.imports: tables of an earlier run, their checksums and their record in the release manifest."""

import hashlib
import json

import pandas as pd
import pytest

from bbp.checks import CheckFailed, CheckLog
from bbp.config import load_config
from bbp.imports import import_tables, imported
from bbp.paper import h2_pam_mismatch
from bbp.publish import publish


@pytest.fixture
def cfg(tmp_path, monkeypatch):
    monkeypatch.setenv("BBP_DATA_DIR", str(tmp_path / "data"))
    monkeypatch.setenv("BBP_RAW_ROOT", str(tmp_path / "raw"))
    monkeypatch.setenv("BBP_GIT_COMMIT", "a" * 40)
    old = tmp_path / "raw" / "old"
    (old / "logs").mkdir(parents=True)
    pd.DataFrame({"unit": ["1"], "share": [0.9]}).to_parquet(old / "reach_scale.parquet")
    pd.DataFrame({"geocode": [1, 1], "year": [2024, 2025]}).to_parquet(old / "predictors.parquet")
    (old / "logs" / "checks_reach.json").write_text(json.dumps({"stage": "reach", "checks": []}), encoding="utf-8")

    def sha(p):
        return hashlib.sha256((old / p).read_bytes()).hexdigest()

    c = load_config(profile="paper")
    c.raw["imports"] = {"dir": "old", "runs": [{"date": "2026-10-19", "first_commit": "698e28f", "files": {
        "reach_scale.parquet": sha("reach_scale.parquet"), "predictors.parquet": sha("predictors.parquet"),
        "checks_reach.json": sha("logs/checks_reach.json")}}]}
    return c


def test_imports_are_marked_in_the_manifest_until_recomputed(cfg):
    ck = CheckLog("imports")
    assert set(import_tables(cfg, ck)) == {"reach_scale.parquet", "predictors.parquet", "checks_reach.json"}
    assert not ck.failures
    assert pd.read_parquet(cfg.data_dir / "processed" / "predictors.parquet")["year"].tolist() == [2024]
    assert "1 of 2 rows" in imported(cfg, "predictors.parquet")["filtered"]

    pd.DataFrame({"year": [2020]}).to_parquet(cfg.out("processed", "rank_shift.parquet"))
    m = json.loads((publish(cfg, CheckLog("publish")) / "manifest.json").read_text(encoding="utf-8"))
    assert m["outputs"]["reach_scale.csv.gz"]["imported"]["date"] == "2026-10-19"
    assert m["checks"]["reach"]["imported"]["first_commit"] == "698e28f"
    assert "imported" not in m["outputs"]["rank_shift.csv.gz"]

    pd.DataFrame({"unit": ["1"], "share": [0.8]}).to_parquet(cfg.out("processed", "reach_scale.parquet"))
    assert imported(cfg, "reach_scale.parquet") is None             # computed again: no longer the imported table


@pytest.mark.parametrize("damage", ["change", "remove"])
def test_nothing_is_imported_when_one_file_is_wrong(cfg, damage):
    p = cfg.raw_root / "old" / "predictors.parquet"
    p.write_bytes(b"x") if damage == "change" else p.unlink()
    ck = CheckLog("imports")
    assert import_tables(cfg, ck) == {}
    assert [c.name for c in ck.failures] == ["import_predictors.parquet"]
    assert not (cfg.data_dir / "processed").exists()


def test_publish_refuses_named_slaughterhouses(cfg):
    pd.DataFrame({"plant_id": ["a"], "family": ["slaughterhouse"], "name": ["Frigorífico Teste"]}).to_parquet(
        cfg.out("processed", "plants.parquet"))
    ck = CheckLog("publish")
    with pytest.raises(CheckFailed, match="release_sif_names_blank"):
        publish(cfg, ck)
    assert not list((cfg.data_dir / "release").rglob("plants.csv.gz"))
    assert "release_sif_names_blank" in [c.name for c in ck.failures]


@pytest.mark.parametrize("newest, mixed", [(2025, {"h2_model_fit": [2024]}), (2024, {})])
def test_h2_models_from_before_a_revision_are_reported(cfg, newest, mixed):
    old = cfg.raw_root / "old" / "h2_model_fit.parquet"
    pd.DataFrame({"crop": ["soybean"]}).to_parquet(old)
    cfg.raw["imports"]["runs"] = [{"date": "2026-10-15", "pam_preliminary": [2024],
                                   "files": {old.name: hashlib.sha256(old.read_bytes()).hexdigest()}}]
    import_tables(cfg, CheckLog("imports"))
    t = cfg.out("interim", "sidra", "t5457.parquet")
    pd.DataFrame({"year": [2024], "source_file": ["x.csv"]}).to_parquet(t)
    t.with_suffix(".meta.json").write_text(json.dumps({"file_years": {"x.csv": [2023, newest]}}), encoding="utf-8")
    assert h2_pam_mismatch(cfg) == mixed
