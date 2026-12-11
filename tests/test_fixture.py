"""Tests for the synthetic two-release fixture builder and deterministic SQL dumper."""

import os

import pandas as pd
import pytest

from bbp.config import load_config
from bbp.fixture import build_synthetic_run, dump_fixture
from bbp.monitor import PLANTS_WHITELIST

URL = os.environ.get("BBP_TEST_DATABASE_URL")


def test_build_synthetic_run_produces_all_crops_and_green_checks(tmp_path):
    cfg = load_config()
    cks = build_synthetic_run(tmp_path, cfg, seed=3)
    assert not cks["monitor"].failures, [(c.name, c.detail) for c in cks["monitor"].failures]
    assert not cks["publish"].failures, [(c.name, c.detail) for c in cks["publish"].failures]

    proc = tmp_path / "processed"
    ca = pd.read_parquet(proc / "crop_area.parquet")
    assert set(ca["crop"].astype(str).unique()) == set(cfg.crops)
    assert {"a_harv_ha", "dec_preliminary", "dec_flag", "harv_flag", "prod_flag"} <= set(ca.columns)

    attrs = pd.read_parquet(proc / "municipality_attributes.parquet")
    assert {"cd_uf", "nm_rgint", "cd_rgi", "nm_rgi", "region", "first_pam_year"} <= set(attrs.columns)

    for name in ("biomass_by_unit", "map_breaks", "source_coverage", "plants",
                 "plants_biomethane_snapshots", "reach_units", "reach_scale"):
        assert (proc / f"{name}.parquet").exists(), name


@pytest.mark.skipif(not URL, reason="set BBP_TEST_DATABASE_URL to run the PostGIS fixture dump test")
def test_dump_fixture_deterministic_and_loads_cleanly(tmp_path):
    import psycopg

    cfg = load_config()
    sql_a = tmp_path / "fixture_a.sql"
    sql_b = tmp_path / "fixture_b.sql"

    info_a = dump_fixture(cfg, sql_a, URL, schema="bbp_fx_test")
    info_b = dump_fixture(cfg, sql_b, URL, schema="bbp_fx_test")

    assert info_a["bytes"] > 10_000
    assert info_a["bytes"] == info_b["bytes"]
    assert len(info_a["releases"]) == 2
    assert sql_a.read_text(encoding="utf-8") == sql_b.read_text(encoding="utf-8")

    # Replay dumped SQL into a fresh schema and verify every view, two releases, whitelist and no Infinity
    with psycopg.connect(URL, autocommit=True) as conn:
        conn.execute("DROP SCHEMA IF EXISTS bbp_fx_test CASCADE")
        conn.execute(sql_a.read_text(encoding="utf-8"))
        with conn.cursor() as cur:
            cur.execute("SELECT release_id, is_current FROM bbp_fx_test.release ORDER BY release_id")
            assert cur.fetchall() == [(1, False), (2, True)]

            cur.execute(
                "SELECT table_name FROM information_schema.views "
                "WHERE table_schema = 'bbp_fx_test' ORDER BY table_name"
            )
            views = [r[0] for r in cur.fetchall()]
            for expected in (
                "v_biomass_by_unit", "v_biomass_by_unit_all",
                "v_map_breaks", "v_map_breaks_all",
                "v_source_coverage", "v_source_coverage_all",
                "v_checks", "v_checks_all",
                "v_plants", "v_plants_all",
                "v_plants_biomethane_snapshots", "v_plants_biomethane_snapshots_all",
                "v_reach_units", "v_reach_units_all",
                "v_reach_scale", "v_reach_scale_all",
                "v_crop_area", "v_crop_area_all",
                "v_unit_ratios", "v_unit_ratios_all",
                "v_n1_municipal", "v_n1_municipal_all",
                "v_municipality_attributes", "v_municipality_attributes_all",
            ):
                assert expected in views, expected

            cur.execute(
                "SELECT column_name FROM information_schema.columns "
                "WHERE table_schema = 'bbp_fx_test' AND table_name = 'plants' ORDER BY ordinal_position"
            )
            assert [r[0] for r in cur.fetchall()] == ["release_id", *PLANTS_WHITELIST]

            cur.execute("SELECT DISTINCT family FROM bbp_fx_test.v_plants")
            fams = {r[0] for r in cur.fetchall()}
            assert {"slaughterhouse", "dairy", "pulp_paper"} <= fams
            assert len(fams) == 9

            cur.execute(
                "SELECT count(*) FROM bbp_fx_test.v_plants "
                "WHERE family IN ('slaughterhouse', 'dairy') AND name IS NOT NULL"
            )
            assert cur.fetchone()[0] == 0

            cur.execute("SELECT count(*) FROM bbp_fx_test.v_reach_scale WHERE radius_all AND radius_km IS NULL")
            assert cur.fetchone()[0] > 0

            cur.execute("SELECT count(DISTINCT release_id) FROM bbp_fx_test.v_biomass_by_unit_all")
            assert cur.fetchone()[0] == 2

            cur.execute("SELECT count(DISTINCT release_id) FROM bbp_fx_test.v_biomass_by_unit")
            assert cur.fetchone()[0] == 1

            cur.execute("SELECT count(*) FROM bbp_fx_test.municipality_geom")
            assert cur.fetchone()[0] == 12
        conn.execute("DROP SCHEMA bbp_fx_test CASCADE")
