"""Synthetic two-release fixture builder and pure-Python deterministic SQL dumper for PILAR-2b tests.

Builds a self-contained synthetic run (12 municipalities in SP/MG, 2020-2025, all 8 crops,
synthetic plants, biomethane snapshots, reach tables and multi-stage check logs), runs the real
`monitor` and `publish` stages and `bbp load` twice (two retained releases) into an isolated
temporary schema, and emits deterministic plain SQL targeting `schema` (default `bbp`) without
depending on `pg_dump`.

Leaves `tests/test_paper.py` untouched. Never writes outside the requested `--out` path.
"""

from __future__ import annotations

import json
import math
import tempfile
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd

from bbp.checks import CheckLog
from bbp.config import Config
from bbp.inventory import n1_table, rank_shift, source_vs_factor_effect
from bbp.load import load
from bbp.pipeline import stage_monitor, stage_publish
from bbp.reconcile import agreement_by_scale


@dataclass
class _SyntheticConfig(Config):
    """Config subclass pinned to a temporary synthetic data_dir, ignoring host BBP_* env vars."""

    _data_dir: Path = Path(".")
    _raw_root: Path = Path(".")

    @property
    def data_dir(self) -> Path:
        return self._data_dir

    @property
    def raw_root(self) -> Path:
        return self._raw_root

FIXTURE_YEARS = [2020, 2021, 2022, 2023, 2024, 2025]
FIXTURE_TIMESTAMP = "2026-01-01T00:00:00Z"
FIXTURE_GIT_COMMIT = "synthetic-fixture"

_CROP_SPECS: list[tuple[str, str, float]] = [
    ("soybean", "mapbiomas_coverage", 3.5),
    ("sugarcane", "mapbiomas_coverage", 75.0),
    ("corn_2nd", "mapbiomas_second_crop", 5.5),
    ("corn_1st", "none", 6.0),
    ("cotton", "mapbiomas_coverage+mapbiomas_second_crop", 4.0),
    ("coffee", "mapbiomas_coverage", 2.0),
    ("citrus", "mapbiomas_coverage", 25.0),
    ("rice", "mapbiomas_coverage", 6.5),
]


def _synthetic_attrs(n: int = 12) -> pd.DataFrame:
    half = n // 2
    codes = 3500000 + np.arange(n, dtype="int64") * 7
    return pd.DataFrame({
        "geocode": codes,
        "name": [f"SynthMun {i:02d}" for i in range(n)],
        "uf": ["SP"] * half + ["MG"] * (n - half),
        "cd_uf": pd.array([35] * half + [31] * (n - half), dtype="Int64"),
        "cd_rgint": pd.array([3501] * half + [3101] * (n - half), dtype="Int64"),
        "nm_rgint": ["Campinas"] * half + ["Belo Horizonte"] * (n - half),
        "cd_rgi": pd.array([350001] * half + [310001] * (n - half), dtype="Int64"),
        "nm_rgi": ["Campinas"] * half + ["Belo Horizonte"] * (n - half),
        "region": ["SE"] * n,
        "area_km2_ibge": [1000.0] * n,
        "is_municipality": [True] * n,
        "amc_id": codes,
        "amc_size": [1] * n,
        "first_pam_year": pd.array([2008] * n, dtype="Int64"),
        "created_after_start": [False] * n,
    })


def _synthetic_area(attrs: pd.DataFrame, *, seed: int, factor: float) -> pd.DataFrame:
    rng = np.random.default_rng(seed)
    rows = []
    for crop, obs_src, yld in _CROP_SPECS:
        for yr in FIXTURE_YEARS:
            dec = np.round(rng.uniform(100.0, 5000.0, len(attrs)) * factor, 2)
            # Leave one municipality zero in 2020 so compact-mode zero filtering is exercised
            if yr == 2020:
                dec[-1] = 0.0
            harv = np.round(dec * 0.96, 2)
            prod = np.round(dec * yld, 2)
            if obs_src == "none":
                obs = np.full(len(attrs), np.nan)
            elif "second_crop" in obs_src and yr == 2025:
                obs = np.full(len(attrs), np.nan)
            else:
                obs = np.round(dec * np.exp(rng.normal(0.0, 0.25, len(attrs))), 2)
                if yr == 2020:
                    obs[-1] = 0.0
            dec_flag = ["zero" if v == 0.0 else "ok" for v in dec]
            rows.append(pd.DataFrame({
                "geocode": attrs["geocode"].to_numpy(),
                "year": yr,
                "crop": crop,
                "a_obs_ha": obs,
                "obs_source": obs_src,
                "a_dec_ha": dec,
                "dec_flag": dec_flag,
                "a_harv_ha": harv,
                "harv_flag": dec_flag,
                "prod_t": prod,
                "prod_flag": dec_flag,
                "dec_preliminary": yr == 2025,
            }))
    out = pd.concat(rows, ignore_index=True)
    out["crop"] = out["crop"].astype("category")
    return out.sort_values(["crop", "geocode", "year"], kind="stable").reset_index(drop=True)


def _synthetic_plants(attrs: pd.DataFrame) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Synthetic plants (including one slaughterhouse row that load.py must strip) + snapshots."""
    plants = pd.DataFrame([
        {
            "plant_id": "suga0000", "site_id": "site0000", "record_id": "anp_ethanol:1",
            "family": "sugarcane_mill", "subtype": "Etanol 1G e Açúcar", "name": "Usina Sintética A",
            "uf": "SP", "municipality": "SynthMun 00", "status": "Em operação", "operating": True,
            "status_reason": "", "lon": -47.75, "lat": -21.75, "capacity": 2.5e6,
            "capacity_unit": "t cane/season", "capacity_note": "synthetic", "residue_link": "field + processing",
            "source": "ANP ethanol plants", "cutoff": "2026-08", "located": "point",
            "municipality_match": True, "geocode": int(attrs["geocode"].iloc[0]), "cd_rgint": 3501,
            "nm_rgint": "Campinas",
        },
        {
            "plant_id": "corn0001", "site_id": "site0001", "record_id": "anp_ethanol:2",
            "family": "corn_ethanol", "subtype": "Etanol Milho Full", "name": "Etanol Milho Sintético B",
            "uf": "SP", "municipality": "SynthMun 01", "status": "Construção", "operating": False,
            "status_reason": "ANP status: Construção", "lon": -48.35, "lat": -21.75, "capacity": 5.0e5,
            "capacity_unit": "t corn/year", "capacity_note": "synthetic", "residue_link": "field + processing",
            "source": "ANP ethanol plants", "cutoff": "2026-08", "located": "point",
            "municipality_match": True, "geocode": int(attrs["geocode"].iloc[1]), "cd_rgint": 3501,
            "nm_rgint": "Campinas",
        },
        {
            "plant_id": "biod0002", "site_id": "site0002", "record_id": "anp_biodiesel:1",
            "family": "biodiesel", "subtype": "biodiesel", "name": "Biodiesel Sintético C",
            "uf": "MG", "municipality": "SynthMun 06", "status": "Operação", "operating": True,
            "status_reason": "", "lon": -48.95, "lat": -22.35, "capacity": 400.0,
            "capacity_unit": "m³ biodiesel/day", "capacity_note": "synthetic", "residue_link": "processing",
            "source": "ANP biodiesel plants", "cutoff": "2026-08", "located": "point",
            "municipality_match": True, "geocode": int(attrs["geocode"].iloc[6]), "cd_rgint": 3101,
            "nm_rgint": "Belo Horizonte",
        },
        {
            "plant_id": "biog0003", "site_id": "site0003", "record_id": "cibiogas:0",
            "family": "biogas", "subtype": "agriculture", "name": "Planta Biogás Sintética D",
            "uf": "SP", "municipality": "SynthMun 02", "status": "Em operação", "operating": True,
            "status_reason": "", "lon": -48.95, "lat": -21.75, "capacity": 2.0,
            "capacity_unit": "scale class", "capacity_note": "synthetic", "residue_link": "processing",
            "source": "MapBiomas / CIBiogás biogas plants", "cutoff": "2026-08", "located": "point",
            "municipality_match": True, "geocode": int(attrs["geocode"].iloc[2]), "cd_rgint": 3501,
            "nm_rgint": "Campinas",
        },
        {
            "plant_id": "biom0004", "site_id": "site0004", "record_id": "anp_biomethane:00000000000100",
            "family": "biomethane", "subtype": "biomethane", "name": "Biometano Sintético E",
            "uf": "SP", "municipality": "SynthMun 00", "status": "last record 08/2026", "operating": True,
            "status_reason": "", "lon": -47.75, "lat": -21.75, "capacity": 25000.0,
            "capacity_unit": "m³ biomethane/day", "capacity_note": "synthetic", "residue_link": "processing",
            "source": "ANP biomethane open data", "cutoff": "08/2026", "located": "municipality",
            "municipality_match": pd.NA, "geocode": int(attrs["geocode"].iloc[0]), "cd_rgint": 3501,
            "nm_rgint": "Campinas",
        },
        {
            "plant_id": "biop0005", "site_id": "site0000", "record_id": "aneel:UTE0001",
            "family": "biomass_power", "subtype": "bagasse", "name": "UTE Sintética F",
            "uf": "SP", "municipality": "SynthMun 00", "status": "Operação", "operating": True,
            "status_reason": "", "lon": -47.75, "lat": -21.75, "capacity": 35000.0,
            "capacity_unit": "kW", "capacity_note": "fuel: Bagaço de Cana de Açúcar", "residue_link": "processing",
            "source": "MapBiomas / ANEEL SIGA biomass UTE", "cutoff": "2026-08", "located": "point",
            "municipality_match": True, "geocode": int(attrs["geocode"].iloc[0]), "cd_rgint": 3501,
            "nm_rgint": "Campinas",
        },
        {
            "plant_id": "pulp0006", "site_id": "site0006", "record_id": "aneel:UTE0002",
            "family": "pulp_paper", "subtype": "black_liquor", "name": "Celulose Sintética G",
            "uf": "SP", "municipality": "SynthMun 03", "status": "operating", "operating": True,
            "status_reason": "", "lon": -49.55, "lat": -21.75, "capacity": 120000.0,
            "capacity_unit": "kW", "capacity_note": "synthetic", "residue_link": "processing",
            "source": "aneel_siga", "cutoff": "2026-12-07", "located": "point",
            "municipality_match": True, "geocode": int(attrs["geocode"].iloc[3]), "cd_rgint": 3501,
            "nm_rgint": "Campinas",
        },
        {
            # MAPA SIF slaughterhouse: kept on the map, but load.py must blank `name` to NULL
            "plant_id": "slaughterhouse_mapa_sif_1001", "site_id": "site0007", "record_id": "sif:0",
            "family": "slaughterhouse", "subtype": "cattle", "name": "Frigorifico Privado Should Be Blanked",
            "uf": "MG", "municipality": "SynthMun 07", "status": "authorised", "operating": pd.NA,
            "status_reason": "", "lon": -49.55, "lat": -22.35, "capacity": np.nan,
            "capacity_unit": "—", "capacity_note": "BOVINO", "residue_link": "processing",
            "source": "mapa_sif", "cutoff": "2026-12-07", "located": "municipality",
            "municipality_match": pd.NA, "geocode": int(attrs["geocode"].iloc[7]), "cd_rgint": 3101,
            "nm_rgint": "Belo Horizonte",
        },
        {
            # MAPA SIF dairy: kept on the map, but load.py must blank `name` to NULL
            "plant_id": "dairy_mapa_sif_2002", "site_id": "site0008", "record_id": "sif:1",
            "family": "dairy", "subtype": "milk_processing", "name": "Laticinio Privado Should Be Blanked",
            "uf": "MG", "municipality": "SynthMun 08", "status": "authorised", "operating": pd.NA,
            "status_reason": "", "lon": -47.75, "lat": -22.95, "capacity": np.nan,
            "capacity_unit": "—", "capacity_note": "LEITE", "residue_link": "processing",
            "source": "mapa_sif", "cutoff": "2026-12-07", "located": "municipality",
            "municipality_match": pd.NA, "geocode": int(attrs["geocode"].iloc[8]), "cd_rgint": 3101,
            "nm_rgint": "Belo Horizonte",
        },
    ])
    snaps = pd.DataFrame([
        {
            "snapshot": "04/2026", "plants": 1, "authorised_m3d": 20000.0, "biogas_capacity_m3d": 40000.0,
            "biogas_processed_m3d": 25000.0, "implied_output_m3d": 12500.0,
            "produced_m3_month": 360000.0, "produced_m3d": 12000.0,
            "produced_compressed_m3_month": 0.0, "production_rows_thousands": 0,
        },
        {
            "snapshot": "08/2026", "plants": 1, "authorised_m3d": 25000.0, "biogas_capacity_m3d": 50000.0,
            "biogas_processed_m3d": 35000.0, "implied_output_m3d": 17500.0,
            "produced_m3_month": 527000.0, "produced_m3d": 17000.0,
            "produced_compressed_m3_month": 0.0, "production_rows_thousands": 0,
        },
    ])
    return plants, snaps


def _synthetic_reach(attrs: pd.DataFrame) -> tuple[pd.DataFrame, pd.DataFrame]:
    units_rows = []
    for lvl, unit_vals in (
        ("municipality", [str(g) for g in attrs["geocode"].iloc[:4]]),
        ("rgint", ["3501", "3101"]),
        ("uf", ["SP", "MG"]),
        ("nation", ["BR"]),
    ):
        for u in unit_vals:
            for r, sh in ((10.0, 0.35), (30.0, 0.70), (50.0, 0.90)):
                units_rows.append({
                    "level": lvl, "unit": u, "pair": "sugarcane|sugarcane_mill",
                    "crop": "sugarcane", "family": "sugarcane_mill",
                    "crop_area_ha": 1000.0, "mean_km": 22.5, "median_km": 18.0,
                    "n_plants": 1, "contested_share": 0.0,
                    "radius_km": r, "within_ha": 1000.0 * sh, "share": sh,
                })
    reach_units = pd.DataFrame(units_rows)

    scale_rows = []
    for res, rule in (("pixel", "pixel"), ("municipality", "area_fraction"), ("rgint", "centroid")):
        for r, sh in ((30.0, 0.70), (100.0, 0.95), (math.inf, 1.0)):
            scale_rows.append({
                "pair": "sugarcane|sugarcane_mill", "crop": "sugarcane", "family": "sugarcane_mill",
                "radius_km": r, "resolution": res, "rule": rule,
                "within_ha": 1000.0 * sh, "crop_area_ha": 1000.0, "share": sh,
            })
    reach_scale = pd.DataFrame(scale_rows)
    return reach_units, reach_scale


def build_synthetic_run(
    data_dir: Path,
    cfg: Config,
    *,
    seed: int = 3,
    factor: float = 1.0,
) -> dict[str, CheckLog]:
    """Populate `data_dir` with a schema-complete synthetic run and execute `monitor` + `publish`."""
    import geopandas as gpd
    from shapely.geometry import box

    proc = data_dir / "processed"
    interim = data_dir / "interim"
    logs = data_dir / "logs"
    proc.mkdir(parents=True, exist_ok=True)
    interim.mkdir(parents=True, exist_ok=True)
    logs.mkdir(parents=True, exist_ok=True)

    attrs = _synthetic_attrs()
    area = _synthetic_area(attrs, seed=seed, factor=factor)
    metrics, units = agreement_by_scale(
        area, attrs, ["municipality", "amc", "rgint", "uf", "nation"], None, [0.1, 0.25], 0.0
    )
    n1 = n1_table(area, attrs, cfg.crops, cfg.factors, ["rgint", "uf", "nation"])
    plants, snaps = _synthetic_plants(attrs)
    reach_units, reach_scale = _synthetic_reach(attrs)

    tables: dict[str, pd.DataFrame] = {
        "municipality_attributes": attrs,
        "crop_area": area,
        "agreement_by_scale": metrics,
        "n1_municipal": n1,
        "source_vs_factor_effect": source_vs_factor_effect(n1),
        "rank_shift": rank_shift(n1),
        "plants": plants,
        "plants_biomethane_snapshots": snaps,
        "reach_units": reach_units,
        "reach_scale": reach_scale,
        **{f"unit_ratios_{s}": t for s, t in units.items()},
    }
    for name, df in tables.items():
        df.to_parquet(proc / f"{name}.parquet", index=False)
    (proc / "reach_meta.json").write_text(json.dumps({"year": 2024}, indent=1), encoding="utf-8")

    geom = [
        box(-48.0 - (i % 4) * 0.6, -22.0 - (i // 4) * 0.6, -47.5 - (i % 4) * 0.6, -21.5 - (i // 4) * 0.6)
        for i in range(len(attrs))
    ]
    gpd.GeoDataFrame(
        attrs[["geocode", "name", "uf", "cd_rgint", "is_municipality"]],
        geometry=geom,
        crs="EPSG:4674",
    ).to_parquet(interim / "municipalities_geom.parquet")

    # Multi-stage synthetic check logs across pipeline groups
    stage_checks = {
        "ingest": [
            {"name": "mesh_unique_geocodes", "passed": True, "severity": "error", "detail": "12 municipalities", "value": 12},
            {"name": "sidra_5457_2025_is_preliminary", "passed": False, "severity": "warn",
             "detail": "IBGE publishes 2025 as preliminary", "value": 2025},
        ],
        "harmonise": [
            {"name": "amc_partition", "passed": True, "severity": "error", "detail": "", "value": None},
        ],
        "reconcile": [
            {"name": "scale_uf_sums_to_nation", "passed": True, "severity": "error", "detail": "max |diff| = 0.000 ha", "value": 0.0},
        ],
        "inventory": [
            {"name": "factors_cover_all_feedstocks", "passed": True, "severity": "error", "detail": "", "value": None},
        ],
        "plants": [
            {"name": "plants_written", "passed": True, "severity": "error", "detail": "7 rows", "value": 7},
        ],
        "reach": [
            {"name": "reach_levels_add_up", "passed": True, "severity": "error", "detail": "", "value": None},
        ],
        "scale": [
            {"name": "scale_converges_to_100", "passed": True, "severity": "error", "detail": "", "value": None},
        ],
    }
    for st, items in stage_checks.items():
        (logs / f"checks_{st}.json").write_text(
            json.dumps({"stage": st, "checks": items}, indent=2, ensure_ascii=False),
            encoding="utf-8",
        )

    # Point cfg at this synthetic data_dir and a non-existent raw_root (no host raw files read)
    raw_syn = {**cfg.raw, "years": {"start": FIXTURE_YEARS[0], "end": FIXTURE_YEARS[-1]}}
    run_cfg = _SyntheticConfig(
        raw=raw_syn,
        repo_root=cfg.repo_root,
        crops=cfg.crops,
        factors=cfg.factors,
        changes=cfg.changes,
        sanitation=cfg.sanitation,
        profile=cfg.profile,
        _data_dir=data_dir,
        _raw_root=data_dir / "_no_raw",
    )

    ck_mon = CheckLog("monitor")
    stage_monitor(run_cfg, ck_mon)
    ck_mon.write(logs / "checks_monitor.json")
    ck_mon.raise_if_failed()

    ck_pub = CheckLog("publish")
    stage_publish(run_cfg, ck_pub)
    ck_pub.write(logs / "checks_publish.json")
    ck_pub.raise_if_failed()

    return {"monitor": ck_mon, "publish": ck_pub}


def _sql_literal(val: Any, col_type: str) -> str:
    if val is None:
        return "NULL"
    if isinstance(val, bool):
        return "TRUE" if val else "FALSE"
    if isinstance(val, int):
        return str(val)
    if isinstance(val, float):
        if math.isnan(val) or math.isinf(val):
            raise ValueError(f"Non-finite float {val!r} cannot be emitted in fixture SQL")
        return repr(val)
    if col_type == "jsonb":
        text = json.dumps(val, ensure_ascii=False, sort_keys=True)
        return "'" + text.replace("'", "''") + "'::jsonb"
    if col_type.startswith("geometry"):
        return f"ST_GeomFromEWKB(decode('{val}', 'hex'))"
    text = str(val)
    return "'" + text.replace("'", "''") + "'"


def dump_schema_sql(conn, source_schema: str, target_schema: str = "bbp") -> str:
    """Emit deterministic plain SQL recreating `source_schema` under `target_schema`.

    Pure Python using psycopg; requires no `pg_dump`. Rows are ordered deterministically.
    """
    lines: list[str] = [
        "-- Biomass Brasil Pipeline (bbp) synthetic test fixture",
        "-- SYNTHETIC DATA ONLY (12 SP/MG municipalities, 2020-2025, 2 releases) — NOT REAL.",
        "-- Generated deterministically by `bbp dump-fixture`.",
        "",
        "BEGIN;",
        "CREATE EXTENSION IF NOT EXISTS postgis;",
        f"DROP SCHEMA IF EXISTS {target_schema} CASCADE;",
        f"CREATE SCHEMA {target_schema};",
        "",
    ]

    with conn.cursor() as cur:
        # 1. Tables in schema
        cur.execute(
            "SELECT table_name FROM information_schema.tables "
            "WHERE table_schema = %s AND table_type = 'BASE TABLE' ORDER BY table_name",
            (source_schema,),
        )
        all_tables = [r[0] for r in cur.fetchall()]
        # Put release first (FK target), then municipality_geom, then data tables alphabetically
        ordered_tables = []
        if "release" in all_tables:
            ordered_tables.append("release")
        if "municipality_geom" in all_tables:
            ordered_tables.append("municipality_geom")
        ordered_tables.extend(t for t in all_tables if t not in ("release", "municipality_geom"))

        for tbl in ordered_tables:
            cur.execute(
                """
                SELECT a.attname, format_type(a.atttypid, a.atttypmod), a.attnotnull
                FROM pg_attribute a
                JOIN pg_class c ON c.oid = a.attrelid
                JOIN pg_namespace n ON n.oid = c.relnamespace
                WHERE n.nspname = %s AND c.relname = %s AND a.attnum > 0 AND NOT a.attisdropped
                ORDER BY a.attnum
                """,
                (source_schema, tbl),
            )
            cols_meta = cur.fetchall()
            col_names = [c[0] for c in cols_meta]
            col_types = [c[1] for c in cols_meta]

            # DDL
            if tbl == "release":
                lines.append(
                    f"""CREATE TABLE {target_schema}.release (
  release_id serial PRIMARY KEY,
  version text NOT NULL,
  label text,
  git_commit text,
  year_start integer,
  year_end integer,
  loaded_at timestamptz NOT NULL DEFAULT now(),
  is_current boolean NOT NULL DEFAULT false,
  row_counts jsonb,
  manifest jsonb
);"""
                )
            elif tbl == "municipality_geom":
                geom_type = dict(zip(col_names, col_types, strict=True))["geom"]
                lines.append(
                    f"""CREATE TABLE {target_schema}.municipality_geom (
  geocode bigint PRIMARY KEY,
  name text,
  uf text,
  geom {geom_type}
);"""
                )
            else:
                col_defs = []
                for name, ctype, notnull in cols_meta:
                    if name == "release_id":
                        col_defs.append(
                            f'  "release_id" integer NOT NULL REFERENCES {target_schema}.release(release_id) ON DELETE CASCADE'
                        )
                    else:
                        nn = " NOT NULL" if notnull else ""
                        col_defs.append(f'  "{name}" {ctype}{nn}')
                lines.append(f'CREATE TABLE {target_schema}."{tbl}" (\n' + ",\n".join(col_defs) + "\n);")

            # Deterministic rows
            select_exprs = [
                f'encode(ST_AsEWKB("{c}"), \'hex\')' if t.startswith("geometry") else f'"{c}"'
                for c, t in zip(col_names, col_types, strict=True)
            ]
            # Order by all non-jsonb/geometry columns deterministically
            order_cols = [
                f'"{c}" ASC NULLS LAST'
                for c, t in zip(col_names, col_types, strict=True)
                if t != "jsonb" and not t.startswith("geometry")
            ]
            order_sql = f" ORDER BY {', '.join(order_cols)}" if order_cols else ""
            cur.execute(
                f'SELECT {", ".join(select_exprs)} FROM {source_schema}."{tbl}"{order_sql}'
            )
            rows = cur.fetchall()
            if rows:
                quoted_cols = ", ".join(f'"{c}"' for c in col_names)
                chunk = 200
                for start in range(0, len(rows), chunk):
                    batch = rows[start:start + chunk]
                    vals_sql = []
                    for r in batch:
                        lits = [_sql_literal(v, t) for v, t in zip(r, col_types, strict=True)]
                        vals_sql.append("  (" + ", ".join(lits) + ")")
                    lines.append(
                        f'INSERT INTO {target_schema}."{tbl}" ({quoted_cols}) VALUES\n'
                        + ",\n".join(vals_sql)
                        + ";"
                    )

            if tbl == "release" and rows:
                lines.append(
                    f"SELECT setval(pg_get_serial_sequence('{target_schema}.release', 'release_id'), "
                    f"(SELECT MAX(release_id) FROM {target_schema}.release));"
                )

            # Non-PK indexes
            cur.execute(
                """
                SELECT i.indexdef
                FROM pg_indexes i
                JOIN pg_class c ON c.relname = i.indexname
                JOIN pg_namespace n ON n.oid = c.relnamespace AND n.nspname = i.schemaname
                LEFT JOIN pg_constraint con ON con.conindid = c.oid
                WHERE i.schemaname = %s AND i.tablename = %s AND con.oid IS NULL
                ORDER BY i.indexname
                """,
                (source_schema, tbl),
            )
            for (idx_def,) in cur.fetchall():
                rewritten = idx_def.replace(f" ON {source_schema}.", f" ON {target_schema}.")
                lines.append(rewritten + ";")
            lines.append("")

        # 2. Views (`v_*` and `v_*_all`)
        cur.execute(
            "SELECT table_name FROM information_schema.views "
            "WHERE table_schema = %s ORDER BY table_name",
            (source_schema,),
        )
        views = [r[0] for r in cur.fetchall()]
        for v in views:
            if v.endswith("_all"):
                base = v[2:-4]
                lines.append(
                    f'CREATE VIEW {target_schema}."{v}" AS SELECT t.* FROM {target_schema}."{base}" t;'
                )
            elif v.startswith("v_"):
                base = v[2:]
                lines.append(
                    f'CREATE VIEW {target_schema}."{v}" AS SELECT t.* FROM {target_schema}."{base}" t '
                    f"JOIN {target_schema}.release r USING (release_id) WHERE r.is_current;"
                )
        lines.append("")

        # 3. Conditional grants to pilar_reader
        if views:
            view_list = ", ".join(f'{target_schema}."{v}"' for v in views)
            lines.append("DO $$ BEGIN")
            lines.append("  IF EXISTS (SELECT 1 FROM pg_roles WHERE rolname = 'pilar_reader') THEN")
            lines.append(f"    GRANT USAGE ON SCHEMA {target_schema} TO pilar_reader;")
            lines.append(f"    GRANT SELECT ON {target_schema}.release TO pilar_reader;")
            if "municipality_geom" in ordered_tables:
                lines.append(f"    GRANT SELECT ON {target_schema}.municipality_geom TO pilar_reader;")
            lines.append(f"    GRANT SELECT ON {view_list} TO pilar_reader;")
            lines.append("  END IF;")
            lines.append("END $$;")
            lines.append("")

    lines.append("COMMIT;")
    lines.append("")
    return "\n".join(lines)


def _normalize_release_metadata(conn, schema: str) -> None:
    """Fix wall-clock timestamps, gzip/gpkg hashes and commit hash for clean SQL diffs."""
    with conn.cursor() as cur:
        cur.execute(f"SELECT release_id, manifest FROM {schema}.release ORDER BY release_id")
        for rid, manifest in cur.fetchall():
            m = dict(manifest or {})
            if "created" in m:
                m["created"] = FIXTURE_TIMESTAMP
            if "git_commit" in m:
                m["git_commit"] = FIXTURE_GIT_COMMIT
            if "python" in m:
                m["python"] = "3.12"
            if isinstance(m.get("outputs"), dict):
                m["outputs"] = {
                    k: ({**v, "sha256": "synthetic"} if isinstance(v, dict) and "sha256" in v else v)
                    for k, v in sorted(m["outputs"].items())
                }
            cur.execute(
                f"UPDATE {schema}.release SET git_commit = %s, loaded_at = %s::timestamptz, manifest = %s::jsonb "
                "WHERE release_id = %s",
                (FIXTURE_GIT_COMMIT, FIXTURE_TIMESTAMP, json.dumps(m, ensure_ascii=False, sort_keys=True), rid),
            )
    conn.commit()


def dump_fixture(
    cfg: Config,
    out_path: Path,
    url: str,
    *,
    schema: str = "bbp",
    build_schema: str = "bbp_fixture_build",
) -> dict[str, Any]:
    """Run two synthetic releases through monitor -> publish -> load and dump deterministic SQL to `out_path`."""
    import psycopg

    with psycopg.connect(url, autocommit=True) as conn:
        conn.execute(f'DROP SCHEMA IF EXISTS "{build_schema}" CASCADE')

    try:
        r_ids = []
        checks_out: dict[str, Any] = {}
        with tempfile.TemporaryDirectory(prefix="bbp_fixture_") as tmp:
            for idx, (label, seed, factor) in enumerate((
                ("SYNTHETIC A (test data, not real)", 3, 1.0),
                ("SYNTHETIC B (test data, not real)", 4, 1.05),
            ), start=1):
                ddir = Path(tmp) / f"r{idx}"
                cks = build_synthetic_run(ddir, cfg, seed=seed, factor=factor)
                raw_copy = {
                    **cfg.raw,
                    "years": {"start": FIXTURE_YEARS[0], "end": FIXTURE_YEARS[-1]},
                    "database": {**cfg.section("database"), "schema": build_schema, "sidra_tables": []},
                }
                run_cfg = _SyntheticConfig(
                    raw=raw_copy,
                    repo_root=cfg.repo_root,
                    crops=cfg.crops,
                    factors=cfg.factors,
                    changes=cfg.changes,
                    sanitation=cfg.sanitation,
                    profile=cfg.profile,
                    _data_dir=ddir,
                    _raw_root=ddir / "_no_raw",
                )
                rid = load(run_cfg, url, label=label, keep=2, with_geometry=True)
                r_ids.append(rid)
                checks_out[f"release_{idx}"] = {
                    st: {
                        "total": len(ck.checks),
                        "passed": sum(c.passed for c in ck.checks),
                        "failed": len(ck.failures),
                        "warnings": sum(not c.passed and c.severity == "warn" for c in ck.checks),
                    }
                    for st, ck in cks.items()
                }

        with psycopg.connect(url) as conn:
            _normalize_release_metadata(conn, build_schema)
            sql = dump_schema_sql(conn, build_schema, target_schema=schema)
            with conn.cursor() as cur:
                cur.execute(
                    "SELECT table_name FROM information_schema.views WHERE table_schema = %s ORDER BY table_name",
                    (build_schema,),
                )
                views = [r[0] for r in cur.fetchall()]
    finally:
        with psycopg.connect(url, autocommit=True) as conn:
            conn.execute(f'DROP SCHEMA IF EXISTS "{build_schema}" CASCADE')

    out_path = Path(out_path)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text(sql, encoding="utf-8", newline="\n")
    return {"out": str(out_path), "bytes": len(sql.encode("utf-8")), "releases": r_ids, "views": views, "checks": checks_out}
