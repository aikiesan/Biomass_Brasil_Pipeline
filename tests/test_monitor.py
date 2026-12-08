"""Unit tests for Biomass Monitor tables: biomass_by_unit, residue, map_breaks, source_coverage, checks."""

import json
import statistics

import numpy as np
import pandas as pd
import pytest

from bbp import monitor as mon
from bbp.checks import CheckLog
from bbp.config import load_config
from bbp.reconcile import agreement_by_scale


def _attrs():
    # 6 municipalities: 3 in SP (rgint 3501), 3 in MG (rgint 3101)
    return pd.DataFrame({
        "geocode": [3500001, 3500002, 3500003, 3100001, 3100002, 3100003],
        "name": ["M1", "M2", "M3", "M4", "M5", "M6"],
        "uf": ["SP", "SP", "SP", "MG", "MG", "MG"],
        "cd_uf": pd.array([35, 35, 35, 31, 31, 31], dtype="Int64"),
        "cd_rgint": pd.array([3501, 3501, 3501, 3101, 3101, 3101], dtype="Int64"),
        "nm_rgint": ["SP-R1"] * 3 + ["MG-R1"] * 3,
        "is_municipality": [True] * 6,
        "amc_id": [3500001, 3500002, 3500003, 3100001, 3100002, 3100003],
        "amc_size": [1] * 6,
    })


def _area(attrs):
    rows = []
    specs = [
        ("soybean", "mapbiomas_coverage", 3.5),
        ("sugarcane", "mapbiomas_coverage", 75.0),
        ("citrus", "mapbiomas_coverage", 25.0),
        ("coffee", "mapbiomas_coverage", 2.0),
        ("corn_2nd", "mapbiomas_second_crop", 5.5),
        ("corn_1st", "none", 6.0),
        ("cotton", "mapbiomas_coverage+mapbiomas_second_crop", 4.0),
        ("rice", "mapbiomas_coverage", 6.5),
    ]
    for crop, obs_src, yld in specs:
        for yr in (2024, 2025):
            for idx, geo in enumerate(attrs["geocode"]):
                # Leave last municipality zero in 2024 to test zero-vs-positive rules
                dec = 0.0 if (idx == 5 and yr == 2024) else float((idx + 1) * 100.0)
                prod = dec * yld
                harv = dec * 0.95
                if obs_src == "none":
                    obs = np.nan
                elif "second_crop" in obs_src and yr == 2025:
                    obs = np.nan
                else:
                    obs = 0.0 if (idx == 5 and yr == 2024) else float((idx + 1) * 110.0)
                rows.append({
                    "geocode": geo,
                    "year": yr,
                    "crop": crop,
                    "a_obs_ha": obs,
                    "obs_source": obs_src,
                    "a_dec_ha": dec,
                    "a_harv_ha": harv,
                    "prod_t": prod,
                    "dec_preliminary": yr == 2025,
                })
    return pd.DataFrame(rows)


def test_biomass_by_unit_long_format_sums_residue_and_separation():
    cfg = load_config()
    attrs = _attrs()
    area = _area(attrs)
    ck = CheckLog("monitor")
    bio = mon.biomass_by_unit(area, attrs, cfg.crops, cfg.factors, ["rgint", "uf", "nation"], ck=ck)

    assert not ck.failures, [(c.name, c.detail) for c in ck.failures]
    assert list(bio.columns) == mon.BIOMASS_COLUMNS
    # Strictly biomass only: no methane/N1 columns, no `variant` column
    assert "variant" not in bio.columns
    assert not any("n1" in c or "ch4" in c or "bmp" in c for c in bio.columns)

    # Declared-only crop (`corn_1st`) must have zero mapbiomas rows
    assert bio[(bio["crop"] == "corn_1st") & (bio["source"] == "mapbiomas")].empty
    assert not bio[(bio["crop"] == "corn_1st") & (bio["source"] == "pam")].empty

    # Scales and unit codes
    assert set(bio["scale"].unique()) == {"municipality", "rgint", "uf", "nation"}
    assert set(bio.loc[bio["scale"] == "nation", "unit"].unique()) == {"BR"}
    assert set(bio.loc[bio["scale"] == "uf", "unit"].unique()) == {"SP", "MG"}
    assert set(bio.loc[bio["scale"] == "rgint", "unit"].unique()) == {"3501", "3101"}

    # Aggregation values: none at municipality, sum_of_municipal above
    assert set(bio.loc[bio["scale"] == "municipality", "aggregation"]) == {"none"}
    assert set(bio.loc[bio["scale"] != "municipality", "aggregation"]) == {"sum_of_municipal"}

    # Cotton and rice: MapBiomas production IS computed (Q2), residue is NULL (never 0)
    for cr in ("cotton", "rice"):
        mb_prod = bio[
            (bio["crop"] == cr) & (bio["source"] == "mapbiomas") & (bio["metric"] == "production")
            & (bio["year"] == 2024) & (bio["scale"] == "nation")
        ]
        assert len(mb_prod) == 1 and mb_prod["value_ref"].iloc[0] > 0
        assert mb_prod["rule"].iloc[0] == "obs_area_x_dec_yield"
        res = bio[(bio["crop"] == cr) & (bio["metric"] == "residue")]
        assert res["value_ref"].isna().all()
        assert res["value_min"].isna().all()
        assert res["value_max"].isna().all()
        assert res["residue_basis"].isna().all()

    # Residue formulas & moisture bases
    cane_res = bio[
        (bio["crop"] == "sugarcane") & (bio["source"] == "pam") & (bio["metric"] == "residue")
        & (bio["scale"] == "nation") & (bio["year"] == 2024)
    ].iloc[0]
    cane_prod = bio[
        (bio["crop"] == "sugarcane") & (bio["source"] == "pam") & (bio["metric"] == "production")
        & (bio["scale"] == "nation") & (bio["year"] == 2024)
    ].iloc[0]["value_ref"]
    assert cane_res["residue_basis"] == "dry_matter"
    assert cane_res["value_ref"] == pytest.approx(cane_prod * 0.14)
    assert cane_res["value_min"] == pytest.approx(cane_prod * 0.12)
    assert cane_res["value_max"] == pytest.approx(cane_prod * 0.15)
    assert cane_res["rule"] == "production_x_residue_ratio"

    citrus_basis = bio[(bio["crop"] == "citrus") & (bio["metric"] == "residue")]["residue_basis"].dropna().unique()
    assert list(citrus_basis) == ["wet"]
    soy_basis = bio[(bio["crop"] == "soybean") & (bio["metric"] == "residue")]["residue_basis"].dropna().unique()
    assert list(soy_basis) == ["as_received"]

    # Area & production leave value_min/value_max/residue_basis NULL
    non_res = bio[bio["metric"] != "residue"]
    assert non_res["value_min"].isna().all() and non_res["value_max"].isna().all()
    assert non_res["residue_basis"].isna().all()


def test_missing_yield_leaves_production_null_and_warns():
    cfg = load_config()
    attrs = _attrs()
    area = pd.DataFrame({
        "geocode": attrs["geocode"],
        "year": [2024] * 6,
        "crop": ["rice"] * 6,
        "a_obs_ha": [100.0] * 6,
        "obs_source": ["mapbiomas_coverage"] * 6,
        "a_dec_ha": [0.0] * 6,
        "a_harv_ha": [0.0] * 6,
        "prod_t": [0.0] * 6,
    })
    ck = CheckLog("monitor")
    bio = mon.biomass_by_unit(area, attrs, cfg.crops, cfg.factors, ["rgint", "uf", "nation"], ck=ck)
    mb_prod = bio[(bio["source"] == "mapbiomas") & (bio["metric"] == "production")]
    assert mb_prod["value_ref"].isna().all()
    assert any(c.name == "monitor_yield_available_rice" and not c.passed and c.severity == "warn" for c in ck.checks)


def test_map_breaks_matches_monitor_service_quantiles_and_fixed_ratio():
    cfg = load_config()
    attrs = _attrs()
    area = _area(attrs)
    bio = mon.biomass_by_unit(area, attrs, cfg.crops, cfg.factors, ["rgint", "uf", "nation"])
    _, units = agreement_by_scale(area, attrs, ["municipality", "rgint", "uf"], None, [0.1, 0.25], 0.0)
    ur = pd.concat(units.values(), ignore_index=True)

    ck = CheckLog("monitor")
    brks = mon.map_breaks(bio, ur, ck=ck)
    assert not ck.failures, [(c.name, c.detail) for c in ck.failures]
    assert list(brks.columns) == mon.MAP_BREAKS_COLUMNS
    assert "nation" not in set(brks["scale"])

    # Exact match to Python statistics.quantiles(..., n=5, method="inclusive") on soybean 2024 PAM area
    soy_24 = brks[
        (brks["scale"] == "municipality") & (brks["year"] == 2024)
        & (brks["crop"] == "soybean") & (brks["metric"] == "area") & (brks["source"] == "pam")
    ].iloc[0]
    expected = statistics.quantiles([100.0, 200.0, 300.0, 400.0, 500.0], n=5, method="inclusive")
    assert [soy_24["edge_1"], soy_24["edge_2"], soy_24["edge_3"], soy_24["edge_4"]] == pytest.approx(expected)
    assert soy_24["n_positive"] == 5

    # Only 2 UFs (< 5 positive) -> all edges NULL
    uf_row = brks[
        (brks["scale"] == "uf") & (brks["year"] == 2024)
        & (brks["crop"] == "soybean") & (brks["metric"] == "area") & (brks["source"] == "pam")
    ].iloc[0]
    assert uf_row["n_positive"] == 2
    assert pd.isna(uf_row["edge_1"]) and pd.isna(uf_row["edge_4"])

    # Residue breaks emitted for BOTH pam and mapbiomas (Q5)
    for src in ("pam", "mapbiomas"):
        r_row = brks[
            (brks["scale"] == "municipality") & (brks["year"] == 2024)
            & (brks["crop"] == "soybean") & (brks["metric"] == "residue") & (brks["source"] == src)
        ].iloc[0]
        assert r_row["n_positive"] == 5 and pd.notna(r_row["edge_1"])

    # Cotton residue has n_positive == 0 and NULL edges
    cot_res = brks[
        (brks["scale"] == "municipality") & (brks["year"] == 2024)
        & (brks["crop"] == "cotton") & (brks["metric"] == "residue") & (brks["source"] == "pam")
    ].iloc[0]
    assert cot_res["n_positive"] == 0 and pd.isna(cot_res["edge_1"])

    # Ratio breaks are fixed [0.5, 0.8, 1.25, 2.0]
    rat = brks[brks["source"] == "ratio"].iloc[0]
    assert rat["classing"] == "fixed" and rat["rule"] == "obs_over_dec"
    assert [rat["edge_1"], rat["edge_2"], rat["edge_3"], rat["edge_4"]] == [0.5, 0.8, 1.25, 2.0]


def test_source_coverage_counts_positive_and_notes():
    cfg = load_config()
    attrs = _attrs()
    area = _area(attrs)
    bio = mon.biomass_by_unit(area, attrs, cfg.crops, cfg.factors, ["rgint", "uf", "nation"])

    ck = CheckLog("monitor")
    cov = mon.source_coverage(area, attrs, bio, cfg.crops, ck=ck)
    assert not ck.failures, [(c.name, c.detail) for c in ck.failures]
    assert list(cov.columns) == mon.SOURCE_COVERAGE_COLUMNS

    # Municipality 2024 soybean has 5 positive (1 zero excluded per Q6) out of 6
    m_soy = cov[
        (cov["scale"] == "municipality") & (cov["year"] == 2024) & (cov["crop"] == "soybean")
    ].set_index("source_key")
    for sk in ("mapbiomas_area", "pam_planted", "pam_harvested", "pam_production", "residue"):
        assert m_soy.loc[sk, "units_with_value"] == 5
        assert m_soy.loc[sk, "units_total"] == 6
        assert m_soy.loc[sk, "modelled"] == False  # noqa: E712

    # pam_harvested aggregated to rgint, uf, nation (Q6)
    uf_harv = cov[
        (cov["scale"] == "uf") & (cov["year"] == 2024) & (cov["crop"] == "soybean")
        & (cov["source_key"] == "pam_harvested")
    ].iloc[0]
    assert uf_harv["units_with_value"] == 2 and uf_harv["units_total"] == 2

    # Exact note_key rules (Q6)
    c1 = cov[(cov["crop"] == "corn_1st") & (cov["source_key"] == "mapbiomas_area")]
    assert (c1["note_key"] == "no_class").all() and (c1["units_with_value"] == 0).all()

    for cr in ("cotton", "rice"):
        rr = cov[(cov["crop"] == cr) & (cov["source_key"] == "residue")]
        assert (rr["note_key"] == "no_residue_ratio").all() and (rr["units_with_value"] == 0).all()

    for cr in ("corn_2nd", "cotton"):
        sc25 = cov[(cov["crop"] == cr) & (cov["source_key"] == "mapbiomas_area") & (cov["year"] == 2025)]
        assert (sc25["note_key"] == "ends_2024_second_crop_raster").all() and (sc25["units_with_value"] == 0).all()
        sc24 = cov[(cov["crop"] == cr) & (cov["source_key"] == "mapbiomas_area") & (cov["year"] == 2024)]
        assert sc24["note_key"].isna().all()


def test_collect_check_logs_and_unknown_stage_fails(tmp_path):
    logs = tmp_path / "logs"
    logs.mkdir()
    (logs / "checks_ingest.json").write_text(json.dumps({
        "stage": "ingest",
        "checks": [
            {"name": "c1", "passed": True, "severity": "error", "detail": "ok", "value": 42},
            {"name": "c2", "passed": False, "severity": "warn", "detail": "prelim", "value": [2025]},
        ],
    }), encoding="utf-8")
    (logs / "checks_plants.json").write_text(json.dumps({
        "stage": "plants",
        "checks": [{"name": "p1", "passed": True, "severity": "error", "detail": "", "value": None}],
    }), encoding="utf-8")
    df = mon.collect_check_logs(logs)
    assert len(df) == 3
    assert set(df.loc[df["stage"] == "ingest", "group"]) == {"ingest"}
    assert set(df.loc[df["stage"] == "plants", "group"]) == {"reach"}
    assert df.loc[df["name"] == "c2", "value"].item() == "[2025]"
    assert pd.isna(df.loc[df["name"] == "p1", "value"].item())

    # Unknown stage must fail loudly, never fall back to a default (Q9)
    (logs / "checks_mystery.json").write_text(json.dumps({
        "stage": "mystery_stage",
        "checks": [{"name": "x", "passed": True, "severity": "error", "detail": "", "value": None}],
    }), encoding="utf-8")
    with pytest.raises(ValueError, match="mystery_stage"):
        mon.collect_check_logs(logs)


def test_audit_plant_person_names_flags_without_dropping():
    df = pd.DataFrame({
        "family": ["biomass_power", "biomass_power", "biogas", "biogas", "biogas"],
        "name": [
            "UTE Santa Cruz",
            "João da Silva",
            "Fazenda Boa Vista",
            "Maria Souza MEI",
            "Pedro 123.456.789-00",
        ],
    })
    rep = mon.audit_plant_person_names(df)
    assert rep["biomass_power"]["total"] == 2
    assert rep["biomass_power"]["bare_personal_name"] == 1
    assert rep["biogas"]["total"] == 3
    assert rep["biogas"]["mei"] == 1
    assert rep["biogas"]["cpf"] == 1
    assert len(df) == 5  # nothing dropped
