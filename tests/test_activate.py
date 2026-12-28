"""`bbp activate` restores an earlier release, and a compact load keeps the cells IBGE marks "not available"."""

import os

import numpy as np
import pandas as pd
import pytest

import bbp.load
from bbp import cli
from bbp.config import load_config
from bbp.load import collect

URL = os.environ.get("BBP_TEST_DATABASE_URL")
LOCAL = "postgresql://u:x@localhost:5433/cp2b_maps"
PROD = "postgresql://u:secret@localhost:5434/cp2b_maps"        # an SSH tunnel: not a local target
VALUES = ["a_obs_ha", "a_dec_ha", "a_harv_ha", "prod_t"]


def _crop_area(data_dir, scale=1.0):
    """Four kinds of row: with values, a true zero, not available with an observed zero, never recorded."""
    flags = ["ok", "zero", "not_available", "no_record"]
    df = pd.DataFrame({
        "geocode": [1, 2, 3, 4], "year": [2020] * 4, "crop": ["soybean"] * 4,
        "a_obs_ha": [10.0 * scale, 0.0, 0.0, np.nan], "obs_source": ["mapbiomas_coverage"] * 4,
        "a_dec_ha": [12.0 * scale, 0.0, np.nan, np.nan], "dec_flag": flags,
        "a_harv_ha": [12.0 * scale, 0.0, np.nan, np.nan], "harv_flag": flags,
        "prod_t": [36.0 * scale, 0.0, np.nan, np.nan], "prod_flag": flags})
    (data_dir / "processed").mkdir(parents=True, exist_ok=True)
    df.to_parquet(data_dir / "processed" / "crop_area.parquet")
    return df


@pytest.fixture
def cfg(tmp_path, monkeypatch):
    monkeypatch.setenv("BBP_DATA_DIR", str(tmp_path))
    c = load_config()
    c.raw.setdefault("database", {}).update(schema="bbp_act_test", sidra_tables=[])
    return c


def test_compact_load_keeps_not_available_cells(cfg):
    full = _crop_area(cfg.data_dir)
    out = collect(cfg)["crop_area"].set_index("geocode")
    assert sorted(out.index) == [1, 3]                                     # true zeros and no_record still go
    assert out.loc[3, ["dec_flag", "harv_flag", "prod_flag"]].tolist() == ["not_available"] * 3
    assert out.loc[3, ["a_dec_ha", "a_harv_ha", "prod_t"]].isna().all()    # missing stays missing, never 0
    assert out.loc[3, "a_obs_ha"] == 0.0                                   # the map did observe: a measured zero
    assert out[VALUES].sum().tolist() == full[VALUES].sum().tolist()


def test_a_crop_area_table_without_flags_still_loads(cfg):
    df = _crop_area(cfg.data_dir).drop(columns=["dec_flag", "harv_flag", "prod_flag"])
    df.to_parquet(cfg.data_dir / "processed" / "crop_area.parquet")
    assert collect(cfg)["crop_area"]["geocode"].tolist() == [1]


@pytest.mark.parametrize("args, code, calls", [
    (["--url", LOCAL], 0, 1),
    (["--url", PROD], 2, 0),                                               # not local: --yes is required
    (["--url", PROD, "--yes"], 0, 1),
    (["--url", LOCAL, "--target", "prod"], 2, 0),
])
def test_activate_command_guard(tmp_path, monkeypatch, args, code, calls):
    seen = []
    monkeypatch.setenv("BBP_DATA_DIR", str(tmp_path))
    monkeypatch.setattr(bbp.load, "activate", lambda url, rid, schema: seen.append((url, rid, schema)))
    assert cli.main(["activate", "7", *args]) == code
    assert len(seen) == calls and all(s[1:] == (7, "bbp") for s in seen)


def test_activate_command_reports_an_unknown_release(tmp_path, monkeypatch):
    def unknown(url, rid, schema):
        raise ValueError(f"no release {rid}")

    monkeypatch.setenv("BBP_DATA_DIR", str(tmp_path))
    monkeypatch.setattr(bbp.load, "activate", unknown)
    assert cli.main(["activate", "99", "--url", LOCAL]) == 1


@pytest.fixture
def db(cfg):
    import psycopg

    with psycopg.connect(URL, autocommit=True) as conn:
        conn.execute("DROP SCHEMA IF EXISTS bbp_act_test CASCADE")
        yield conn
        conn.execute("DROP SCHEMA IF EXISTS bbp_act_test CASCADE")


@pytest.mark.skipif(not URL, reason="set BBP_TEST_DATABASE_URL to run the PostGIS integration test")
def test_activate_restores_an_earlier_release(cfg, db):
    from bbp.load import activate, load, status

    def shown():
        return db.execute("SELECT release_id, a_obs_ha FROM bbp_act_test.v_crop_area WHERE geocode = 1").fetchall()

    _crop_area(cfg.data_dir)
    r1 = load(cfg, URL, label="first")
    _crop_area(cfg.data_dir, scale=2.0)
    r2 = load(cfg, URL, label="second")
    assert shown() == [(r2, 20.0)]

    activate(URL, r1, "bbp_act_test")
    assert shown() == [(r1, 10.0)]
    assert status(URL, "bbp_act_test").set_index("release_id")["is_current"].to_dict() == {r1: True, r2: False}
    assert db.execute("SELECT count(*) FROM bbp_act_test.v_crop_area_all").fetchone()[0] == 4      # nothing deleted

    with pytest.raises(ValueError, match="no release 999"):
        activate(URL, 999, "bbp_act_test")
    assert shown() == [(r1, 10.0)]                                         # a refused id changes nothing

    activate(URL, r2, "bbp_act_test")
    assert shown() == [(r2, 20.0)]


@pytest.mark.skipif(not URL, reason="set BBP_TEST_DATABASE_URL to run the PostGIS integration test")
def test_activate_in_a_database_without_releases(cfg, db):
    from bbp.load import activate

    with pytest.raises(ValueError, match="no release 1"):
        activate(URL, 1, "bbp_act_test")


@pytest.mark.skipif(not URL, reason="set BBP_TEST_DATABASE_URL to run the PostGIS integration test")
def test_not_available_cells_reach_the_view_as_null(cfg, db):
    from bbp.load import load

    _crop_area(cfg.data_dir)
    load(cfg, URL)
    rows = db.execute("SELECT geocode, a_obs_ha, a_dec_ha, a_harv_ha, prod_t, dec_flag "
                      "FROM bbp_act_test.v_crop_area ORDER BY geocode").fetchall()
    assert rows == [(1, 10.0, 12.0, 12.0, 36.0, "ok"), (3, 0.0, None, None, None, "not_available")]
