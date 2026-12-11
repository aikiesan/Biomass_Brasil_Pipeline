import json
import os
from urllib.parse import urlparse, urlunparse

import numpy as np
import pandas as pd
import pytest

from bbp.config import load_config
from bbp.load import (
    _assert_plants_whitelist,
    _drop_empty,
    collect_sidra,
    is_local,
    pg_type,
    prepare_plants,
    prepare_reach_scale,
    prepare_reach_units,
    read_dotenv,
)
from bbp.monitor import PLANTS_WHITELIST


def test_helpers(tmp_path):
    assert is_local("postgresql://bbp:x@localhost:5433/cp2b_maps")
    assert is_local("postgresql://bbp:x@db:5432/cp2b_maps")
    assert not is_local("postgresql://u:x@db.abc.supabase.co:5432/postgres")
    assert not is_local("postgresql://u:x@localhost:5434/cp2b_maps")  # SSH tunnel to a server
    assert is_local("postgresql://u:x@cp2b-db-dev:5432/cp2b_maps")    # PILAR-2b dev container
    assert not is_local("postgresql://u:x@host.docker.internal:5434/cp2b_maps")
    env = tmp_path / ".env"
    env.write_text("# comment\nBBP_DATABASE_URL='postgresql://a@b/c'\n", encoding="utf-8")
    assert read_dotenv(env)["BBP_DATABASE_URL"] == "postgresql://a@b/c"
    df = pd.DataFrame({"i": [1], "f": [1.5], "b": [True], "s": ["x"]})
    assert [pg_type(df[c]) for c in df] == ["bigint", "double precision", "boolean", "text"]
    d = pd.DataFrame({"a": [0, None, 3], "b": [None, 0, 0]})
    assert len(_drop_empty(d, ["a", "b"])) == 1


def _sidra_parquet(data_dir, table=3939):
    d = data_dir / "interim" / "sidra"
    d.mkdir(parents=True, exist_ok=True)
    df = pd.DataFrame({"table": [table] * 3, "survey": ["PPM"] * 3, "geocode": [1, 1, 2], "name": ["A", "A", "B"],
                       "year": [2025] * 3, "product": ["Bovino", "Bovino", "Bovino"],
                       "variable": ["Efetivo dos rebanhos (Cabeças)", "value_thousand_brl", "Efetivo dos rebanhos (Cabeças)"],
                       "variable_raw": ["x"] * 3, "unit": ["Cabeças", None, "Cabeças"], "value": [10.0, 5.0, None],
                       "flag": ["ok", "ok", "not_available"], "preliminary": [True] * 3, "source_file": ["f.xlsx"] * 3})
    for c in ("product", "variable", "unit", "flag"):
        df[c] = df[c].astype("category")
    df.to_parquet(d / f"t{table}.parquet")


def test_collect_sidra_keeps_missing_cells_and_drops_excluded_variables(tmp_path, monkeypatch):
    _sidra_parquet(tmp_path)
    monkeypatch.setenv("BBP_DATA_DIR", str(tmp_path))
    cfg = load_config()
    cfg.raw["database"] = {"sidra_tables": [3939, 74], "sidra_exclude_variables": ["value_thousand_brl"]}
    df = collect_sidra(cfg)  # table 74 absent: skipped with a warning
    assert len(df) == 2                                   # the "..." cell is kept (flag says why it is empty)
    assert "sidra_table" in df and "table" not in df      # "table" is an SQL keyword
    assert "name" not in df and "variable_raw" not in df
    assert df.loc[df["geocode"] == 2, "flag"].item() == "not_available"


def test_prepare_plants_enforces_whitelist_and_anonymises_sif():
    raw = pd.DataFrame({
        "plant_id": ["suga0000", "biom0001", "slau0002", "dair0003"],
        "site_id": ["site0000", "site0001", "site0002", "site0003"],
        "record_id": ["anp_ethanol:1", "anp_biomethane:12345678000199", "sif:0", "sif:1"],
        "family": ["sugarcane_mill", "biomethane", "slaughterhouse", "dairy"],
        "subtype": ["Etanol 1G", "biomethane", "cattle", "milk_processing"],
        "name": ["Usina A", "Biometano B", "Frigorifico C", "Laticinio D"],
        "status": ["Em operação", "last record 08/2026", "authorised", "authorised"],
        "operating": [True, True, pd.NA, pd.NA],
        "lon": [-47.8, -51.5, -48.0, -49.0],
        "lat": [-21.1, -22.4, -20.0, -21.5],
        "located": ["point", "municipality", "municipality", "municipality"],
        "source": ["anp_etanol", "epe_biometano", "mapa_sif", "mapa_sif"],
        "cnpj": ["00.000.000/0001-00"] * 4,
        "capacity": [3.0e6, 20000.0, np.nan, np.nan],
        "capex_brl": [1e7, 2e7, 3e7, 4e7],  # financial column must never reach DB
    })
    clean = prepare_plants(raw)
    assert list(clean.columns) == list(PLANTS_WHITELIST)
    assert len(clean) == 4  # SIF rows kept, never dropped
    assert "slaughterhouse" in set(clean["family"]) and "dairy" in set(clean["family"])
    assert "cnpj" not in clean.columns and "capex_brl" not in clean.columns
    assert "capacity" not in clean.columns and "record_id" not in clean.columns
    assert pg_type(clean["operating"]) == "boolean"
    idx = clean.set_index("plant_id")
    assert idx.loc["suga0000", "name"] == "Usina A"
    assert idx.loc["suga0000", "position_precision"] == "published"
    assert idx.loc["biom0001", "position_precision"] == "municipality"
    assert pd.isna(idx.loc["slau0002", "name"])
    assert pd.isna(idx.loc["dair0003", "name"])
    assert pd.isna(idx.loc["slau0002", "operating"])

    # Extra column must fail hard
    with pytest.raises(ValueError, match="strict whitelist"):
        _assert_plants_whitelist(clean.assign(revenue_brl=1.0))

    # Non-null SIF name must fail hard
    bad_sif = clean.copy()
    bad_sif.loc[bad_sif["family"] == "slaughterhouse", "name"] = "Leaked Name"
    with pytest.raises(ValueError, match="MAPA SIF"):
        _assert_plants_whitelist(bad_sif)

    # Unknown `located` must fail hard
    bad_loc = raw.iloc[:1].assign(located="centroid")
    with pytest.raises(ValueError, match="unmapped 'located'"):
        prepare_plants(bad_loc)


def test_prepare_reach_units_and_scale_transforms_for_db_only(tmp_path, monkeypatch):
    proc = tmp_path / "processed"
    proc.mkdir()
    (proc / "reach_meta.json").write_text(json.dumps({"year": 2024}), encoding="utf-8")
    monkeypatch.setenv("BBP_DATA_DIR", str(tmp_path))
    cfg = load_config()

    ru = pd.DataFrame({
        "level": ["municipality", "nation"], "unit": ["3500001", "BR"], "pair": ["sugarcane|sugarcane_mill"] * 2,
        "crop": ["sugarcane"] * 2, "family": ["sugarcane_mill"] * 2, "crop_area_ha": [100.0, 100.0],
        "mean_km": [5.0, 5.0], "median_km": [4.0, 4.0], "n_plants": [1, 1], "contested_share": [0.0, 0.0],
        "radius_km": [30.0, 30.0], "within_ha": [80.0, 80.0], "share": [0.8, 0.8],
    })
    ru_db = prepare_reach_units(ru, cfg)
    assert (ru_db["year"] == 2024).all()
    assert (ru_db["rule"] == "pixel_sum").all()
    assert list(ru_db["spatial_unit"]) == ["municipality", "nation"]
    assert "rule" not in ru.columns  # original frame untouched

    rs = pd.DataFrame({
        "pair": ["sugarcane|sugarcane_mill"] * 2, "crop": ["sugarcane"] * 2, "family": ["sugarcane_mill"] * 2,
        "radius_km": [30.0, np.inf], "resolution": ["pixel", "municipality"],
        "rule": ["pixel", "area_fraction"], "within_ha": [80.0, 100.0], "crop_area_ha": [100.0, 100.0],
        "share": [0.8, 1.0],
    })
    rs_db = prepare_reach_scale(rs)
    assert rs_db["radius_all"].tolist() == [False, True]
    assert rs_db["radius_km"].iloc[0] == 30.0 and pd.isna(rs_db["radius_km"].iloc[1])
    assert rs_db["spatial_unit"].tolist() == ["pixel", "municipality"]
    assert np.isinf(rs["radius_km"].iloc[1])  # original frame untouched


URL = os.environ.get("BBP_TEST_DATABASE_URL")


def _url_as_role(url: str, role: str, password: str) -> str:
    p = urlparse(url)
    host = p.hostname or "localhost"
    port = f":{p.port}" if p.port else ""
    return urlunparse(p._replace(netloc=f"{role}:{password}@{host}{port}"))


@pytest.mark.skipif(not URL, reason="set BBP_TEST_DATABASE_URL to run the PostGIS integration test")
def test_load_roundtrip(tmp_path, monkeypatch):
    import psycopg
    from psycopg import errors as pg_errors

    from bbp.load import load, status

    proc = tmp_path / "processed"
    proc.mkdir()
    logs = tmp_path / "logs"
    logs.mkdir()
    pd.DataFrame({"geocode": [1, 2], "year": [2020, 2020], "crop": ["soybean", "soybean"],
                  "a_obs_ha": [10.0, 0.0], "a_dec_ha": [12.0, 0.0], "a_harv_ha": [12.0, None],
                  "prod_t": [36.0, None], "obs_source": ["mapbiomas_coverage"] * 2, "dec_flag": ["ok", "zero"]}
                 ).to_parquet(proc / "crop_area.parquet")
    pd.DataFrame({"year": [2020], "n_units": [2], "spearman_rho": [0.9], "top_decile_turnover": [0.0]}
                 ).to_parquet(proc / "rank_shift.parquet")
    pd.DataFrame({
        "scale": ["municipality"] * 3, "unit": ["1", "2", "3"], "year": [2020] * 3, "crop": ["soybean"] * 3,
        "source": ["pam"] * 3, "metric": ["area"] * 3, "value_ref": [12.0, 0.0, np.nan],
        "value_min": [np.nan] * 3, "value_max": [np.nan] * 3, "unit_of_measure": ["ha"] * 3,
        "residue_basis": [None] * 3, "rule": ["pam_declared"] * 3, "aggregation": ["none"] * 3,
        "spatial_unit": ["municipality"] * 3,
    }).to_parquet(proc / "biomass_by_unit.parquet")
    pd.DataFrame({
        "plant_id": ["suga0000", "slau0001"], "family": ["sugarcane_mill", "slaughterhouse"],
        "subtype": ["Etanol 1G", "cattle"], "name": ["Usina A", "Frig B"],
        "status": ["Em operação", "authorised"], "operating": pd.array([True, pd.NA], dtype="boolean"),
        "lon": [-47.8, -48.0], "lat": [-21.1, -20.0], "located": ["point", "municipality"],
        "source": ["anp_etanol", "mapa_sif"], "capacity": [1.0e6, np.nan],
    }).to_parquet(proc / "plants.parquet")
    pd.DataFrame({
        "pair": ["sugarcane|sugarcane_mill"] * 2, "crop": ["sugarcane"] * 2, "family": ["sugarcane_mill"] * 2,
        "radius_km": [30.0, np.inf], "resolution": ["pixel", "municipality"],
        "rule": ["pixel", "area_fraction"], "within_ha": [80.0, 100.0], "crop_area_ha": [100.0, 100.0],
        "share": [0.8, 1.0],
    }).to_parquet(proc / "reach_scale.parquet")
    (logs / "checks_ingest.json").write_text(json.dumps({
        "stage": "ingest",
        "checks": [{"name": "ok_check", "passed": True, "severity": "error", "detail": "fine", "value": 1}],
    }), encoding="utf-8")
    _sidra_parquet(tmp_path)
    monkeypatch.setenv("BBP_DATA_DIR", str(tmp_path))
    cfg = load_config()
    cfg.raw.setdefault("database", {}).update(schema="bbp_test", sidra_tables=[3939])

    reader_pw = "test_reader_pw"
    with psycopg.connect(URL, autocommit=True) as conn:
        conn.execute("DROP SCHEMA IF EXISTS bbp_test CASCADE")
        if conn.execute("SELECT 1 FROM pg_roles WHERE rolname = 'pilar_reader'").fetchone() is None:
            conn.execute(f"CREATE ROLE pilar_reader LOGIN PASSWORD '{reader_pw}'")
        else:
            conn.execute(f"ALTER ROLE pilar_reader WITH LOGIN PASSWORD '{reader_pw}'")
        db_name = conn.execute("SELECT current_database()").fetchone()[0]
        conn.execute(f'GRANT CONNECT ON DATABASE "{db_name}" TO pilar_reader')

    r1 = load(cfg, URL, label="first")
    r2 = load(cfg, URL, label="second", keep=2)
    assert r2 == r1 + 1
    with psycopg.connect(URL) as conn:
        n = conn.execute("SELECT count(*) FROM bbp_test.v_crop_area").fetchone()[0]
        n_all = conn.execute("SELECT count(*) FROM bbp_test.v_crop_area_all").fetchone()[0]
        n_bio = conn.execute("SELECT count(*) FROM bbp_test.v_biomass_by_unit").fetchone()[0]
        releases = conn.execute("SELECT count(*) FROM bbp_test.release").fetchone()[0]
        sidra = conn.execute("SELECT count(*), count(value) FROM bbp_test.v_sidra WHERE sidra_table = 3939").fetchone()
        p_cols = [
            r[0] for r in conn.execute(
                "SELECT column_name FROM information_schema.columns "
                "WHERE table_schema = 'bbp_test' AND table_name = 'plants' ORDER BY ordinal_position"
            ).fetchall()
        ]
        p_rows = conn.execute(
            "SELECT plant_id, name, family, operating, position_precision FROM bbp_test.v_plants ORDER BY plant_id"
        ).fetchall()
        rs_rows = conn.execute(
            "SELECT radius_km, radius_all FROM bbp_test.v_reach_scale ORDER BY radius_all"
        ).fetchall()
        chk = conn.execute("SELECT stage, \"group\", name FROM bbp_test.v_checks").fetchall()
    assert n == 1           # compact mode dropped the all-zero row
    assert n_all == 2       # both retained releases visible via v_*_all
    assert n_bio == 1       # compact mode dropped value_ref == 0 and NULL
    assert releases == 2    # --keep 2 retained both releases
    assert sidra == (2, 1)  # value_thousand_brl excluded; the "..." cell kept as NULL
    assert p_cols == ["release_id", *PLANTS_WHITELIST]
    assert p_rows == [
        ("slau0001", None, "slaughterhouse", None, "municipality"),
        ("suga0000", "Usina A", "sugarcane_mill", True, "published"),
    ]
    assert rs_rows == [(30.0, False), (None, True)]
    assert chk == [("ingest", "ingest", "ok_check")]

    # pilar_reader can SELECT every v_* and v_*_all view, and cannot write (Q10)
    reader_url = _url_as_role(URL, "pilar_reader", reader_pw)
    with psycopg.connect(reader_url) as rconn:
        assert rconn.execute("SELECT count(*) FROM bbp_test.v_biomass_by_unit").fetchone()[0] == 1
        assert rconn.execute("SELECT count(*) FROM bbp_test.v_biomass_by_unit_all").fetchone()[0] == 2
        assert rconn.execute("SELECT count(*) FROM bbp_test.v_plants").fetchone()[0] == 2
        assert rconn.execute("SELECT count(*) FROM bbp_test.v_checks").fetchone()[0] == 1
        with pytest.raises(pg_errors.InsufficientPrivilege):
            rconn.execute("DELETE FROM bbp_test.biomass_by_unit")
        rconn.rollback()

    # Verify --keep 1 prunes older releases via cascade
    r3 = load(cfg, URL, label="third", keep=1)
    assert r3 == r2 + 1
    st = status(URL, "bbp_test")
    assert st["is_current"].tolist() == [True]
    with psycopg.connect(URL, autocommit=True) as conn:
        conn.execute("DROP SCHEMA bbp_test CASCADE")


def test_git_head_without_git_binary(tmp_path):
    from bbp.publish import _read_git_head

    g = tmp_path / ".git"
    (g / "refs" / "heads").mkdir(parents=True)
    (g / "HEAD").write_text("ref: refs/heads/main\n")
    (g / "refs" / "heads" / "main").write_text("abc123\n")
    assert _read_git_head(tmp_path) == "abc123"
    (g / "refs" / "heads" / "main").unlink()
    (g / "packed-refs").write_text("# pack-refs\ndef456 refs/heads/main\n")
    assert _read_git_head(tmp_path) == "def456"
