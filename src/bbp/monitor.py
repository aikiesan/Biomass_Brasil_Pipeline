"""Biomass Monitor tables: biomass stocks by unit, residue mass, map breaks and source coverage.

Scope: biomass only (crop area in ha, production in t, residue mass in t). No methane potential
(N1–N4) or conversion-factor methane columns (TS, VS/TS, BMP) appear in any table produced here.

Key design rules:
* MapBiomas (observed) and IBGE PAM (declared) stay on separate rows (`source`) and are NEVER
  merged into one number. Declared-only crops (`obs_source == "none"`, e.g. `corn_1st`) have no
  `mapbiomas` rows.
* `biomass_by_unit` is long by `metric` (`area | production | residue`) so every value carries
  its own single-code `rule`, `aggregation`, `spatial_unit`, `unit_of_measure` and (for residue)
  `residue_basis`.
* Upper scales (`rgint`, `uf`, `nation`) are sums of municipal values per source independently.
  Because `v_unit_ratios` keeps only matched `(a_obs_ha, a_dec_ha)` pairs and drops `corn_1st`
  plus municipal `mesh_mismatch` rows, `rgint` and `uf` sums in `biomass_by_unit` can differ
  from `v_unit_ratios`. `unit_ratios` itself is left untouched.
* Residue mass is `production_t × g` from `config/conversion_factors.yaml`. Crops with no
  feedstock (`cotton`, `rice`) stay NULL (never 0). Because residue moisture bases differ across
  feedstocks (`dry_matter`, `wet`, `as_received`), residue is NEVER summed across crops.
* Compact database loading drops rows whose `value_ref` is 0 or NULL; a missing row in
  `bbp.biomass_by_unit` therefore means "zero or not reported".
"""

from __future__ import annotations

import json
import re
import statistics
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd

from bbp.checks import CheckLog
from bbp.inventory import yields_with_fallback

SCALES = ("municipality", "rgint", "uf", "nation")
MAP_SCALES = ("municipality", "rgint", "uf")
SOURCES = ("mapbiomas", "pam")
METRICS = ("area", "production", "residue")
RATIO_BREAKS = (0.5, 0.8, 1.25, 2.0)

RESIDUE_BASES = frozenset({"dry_matter", "wet", "as_received"})
ALLOWED_RULES = frozenset({
    "mapbiomas_zonal_sum",
    "pam_declared",
    "obs_area_x_dec_yield",
    "production_x_residue_ratio",
    "obs_over_dec",
    "pixel_sum",
    "area_fraction",
    "centroid",
    "representative_point",
    "pixel",
})
ALLOWED_AGGREGATIONS = frozenset({"none", "sum_of_municipal"})

BIOMASS_COLUMNS = [
    "scale",
    "unit",
    "year",
    "crop",
    "source",
    "metric",
    "value_ref",
    "value_min",
    "value_max",
    "unit_of_measure",
    "residue_basis",
    "rule",
    "aggregation",
    "spatial_unit",
]

MAP_BREAKS_COLUMNS = [
    "scale",
    "year",
    "crop",
    "metric",
    "source",
    "classing",
    "edge_1",
    "edge_2",
    "edge_3",
    "edge_4",
    "n_positive",
    "spatial_unit",
    "rule",
]

SOURCE_COVERAGE_COLUMNS = [
    "scale",
    "year",
    "crop",
    "source_key",
    "units_with_value",
    "units_total",
    "modelled",
    "note_key",
    "spatial_unit",
    "rule",
]

# Explicit mapping from pipeline stage name to Monitor check group.
# Any unknown stage fails validation rather than falling back to a default.
STAGE_GROUP: dict[str, str] = {
    "ingest": "ingest",
    "sanitation": "ingest",
    "second_crop": "ingest",
    "border_share": "ingest",
    "landcover": "ingest",
    "harmonise": "harmonise",
    "area": "harmonise",
    "reconcile": "reconcile",
    "analyse": "reconcile",
    "inventory": "inventory",
    "reach": "reach",
    "plants": "reach",
    "scale": "reach",
    "monitor": "monitor",
    "imports": "ingest",
    "publish": "publish",
    "paper": "publish",
    "figures": "publish",
    "explore": "publish",
    "demo": "publish",
}

PLANTS_WHITELIST = (
    "plant_id",
    "name",
    "lon",
    "lat",
    "family",
    "subtype",
    "status",
    "operating",
    "position_precision",
)
PLANTS_ALLOWED_FAMILIES = frozenset({
    "sugarcane_mill",
    "corn_ethanol",
    "biodiesel",
    "biogas",
    "biomethane",
    "biomass_power",
    "pulp_paper",
    "slaughterhouse",
    "dairy",
    "wood_products",
    "charcoal_steel",
    "agro_processing",
    "organic_waste",
})
SIF_FAMILIES = frozenset({"slaughterhouse", "dairy"})
SIF_SOURCES = frozenset({"mapa_sif", "MapBiomas / MAPA SIF slaughterhouses"})
LOCATED_TO_PRECISION = {
    "point": "published",
    "registry": "published",
    "municipality": "municipality",
    "municipality_centroid": "municipality",
}


def is_sif_mask(df: pd.DataFrame) -> pd.Series:
    """Boolean mask selecting MAPA SIF rows (slaughterhouses, dairies, or source == mapa_sif)."""
    mask = pd.Series(False, index=df.index, dtype=bool)
    if "family" in df.columns:
        mask |= df["family"].astype(str).isin(SIF_FAMILIES)
    if "source" in df.columns:
        src = df["source"].fillna("").astype(str)
        mask |= src.isin(SIF_SOURCES) | src.str.contains("mapa_sif|mapa sif", case=False, regex=True)
    if "plant_id" in df.columns:
        pid = df["plant_id"].fillna("").astype(str)
        mask |= pid.str.contains("mapa_sif", case=False, regex=False)
    return mask

_CPF_RE = re.compile(r"\b\d{3}\.?\d{3}\.?\d{3}-?\d{2}\b")
_MEI_RE = re.compile(r"\bMEI\b", re.IGNORECASE)
_ENTITY_WORDS = frozenset({
    "LTDA", "SA", "S/A", "S.A", "S.A.", "EIRELI", "EPP", "ME", "CIA", "COMPANHIA",
    "COOP", "COOPERATIVA", "USINA", "UTE", "PCH", "CGH", "UHE", "BIOGAS", "BIOMETANO",
    "ENERGIA", "ENERGETICA", "CENTRAL", "TERMELETRICA", "FAZENDA", "GRANJA", "SITIO",
    "ESTANCIA", "CHACARA", "AGRO", "AGROPECUARIA", "AGROINDUSTRIAL", "INDUSTRIA",
    "INDUSTRIAL", "COMERCIO", "ATERRO", "ETE", "SANEAMENTO", "PREFEITURA", "MUNICIPIO",
    "UNIVERSIDADE", "INSTITUTO", "EMBRAPA", "CONDOMINIO", "GRUPO", "DESTILARIA",
    "ENGENHO", "SUCROENERGETICA", "ALCOOL", "ETANOL", "BIODIESEL", "PAPEL", "CELULOSE",
    "MADEIRA", "MADEIREIRA", "SERRARIA", "CERAMICA", "FRIGORIFICO", "LATICINIO",
    "LATICINIOS", "ALIMENTOS", "BEBIDAS", "BRASIL", "BRASILEIRA", "PARQUE", "PROJETO",
    "PLANTA", "UNIDADE", "COMPLEXO", "ESTACAO", "GERACAO", "GERADORA", "ELETRICA",
    "COMBUSTIVEIS", "RENOVAVEIS", "BIOMASSA", "RESIDUOS", "AMBIENTAL", "SUSTENTAVEL",
    "SUINOCULTURA", "AVICULTURA", "PECUARIA", "AGRICOLA", "FAZ", "STA", "STO",
    "CTR", "CONSORCIO", "ASSOCIACAO", "UNIAO", "CENTRO", "TECNOLOGICO", "PRODUTOS",
    "AGROINDUSTRIA", "CARNES", "SUINAS", "GAS", "VERDE", "BIOENERGIA", "COGERACAO",
    "BIOELETRICIDADE", "ECOPARQUE", "TERMOELETRICA", "ATLETICA", "BANCARIA", "MILK",
    "ALIMENTICIOS", "ALIMENTICIA", "MUNICIPAL", "SERVICO", "AUTONOMO",
})
_NAME_PREPS = frozenset({"DA", "DE", "DO", "DAS", "DOS", "E"})


def _unit_str(series: pd.Series) -> pd.Series:
    """Integer/Int64/string unit code -> clean string without '.0' suffix."""
    if pd.api.types.is_numeric_dtype(series):
        return series.astype("Int64").astype(str)
    return series.astype(str)


def _metric_block(
    base: pd.DataFrame,
    *,
    source: str,
    metric: str,
    value_ref: np.ndarray,
    value_min: np.ndarray | None,
    value_max: np.ndarray | None,
    unit_of_measure: str,
    residue_basis: str | None,
    rule: str,
) -> pd.DataFrame:
    n = len(base)
    nan_arr = np.full(n, np.nan, dtype=float)
    out = base.copy()
    out["source"] = source
    out["metric"] = metric
    out["value_ref"] = np.asarray(value_ref, dtype=float)
    out["value_min"] = nan_arr if value_min is None else np.asarray(value_min, dtype=float)
    out["value_max"] = nan_arr if value_max is None else np.asarray(value_max, dtype=float)
    out["unit_of_measure"] = unit_of_measure
    out["residue_basis"] = residue_basis
    out["rule"] = rule
    return out


def biomass_by_unit(
    area: pd.DataFrame,
    attrs: pd.DataFrame,
    crops: dict[str, dict[str, Any]],
    factors: dict[str, Any],
    fallback: list[str],
    ck: CheckLog | None = None,
) -> pd.DataFrame:
    """Build the long-format `biomass_by_unit` table across municipality, rgint, uf and nation.

    Each source (`mapbiomas`, `pam`) is aggregated independently from municipal `crop_area` so
    `sum(unit) == sum(municipal)` holds for every upper scale. This can differ from
    `v_unit_ratios` at `rgint` and `uf` because `v_unit_ratios` restricts to matched cells.
    """
    df = area.copy()
    df["crop"] = df["crop"].astype(str)
    feedstocks = (factors or {}).get("feedstocks") or {}

    obs_crops = sorted(df.loc[df["obs_source"] != "none", "crop"].unique().tolist())
    obs_yields = (
        yields_with_fallback(df[df["crop"].isin(obs_crops)].copy(), attrs, fallback)
        if obs_crops
        else df.iloc[0:0].assign(yield_t_ha=np.nan, yield_source=None)
    )

    # Check Q2: warn if an observed crop has positive area with no declared yield anywhere.
    if ck is not None:
        for crop in obs_crops:
            sub_y = obs_yields[obs_yields["crop"] == crop]
            need_y = sub_y["a_obs_ha"].fillna(0) > 0
            miss_y = need_y & sub_y["yield_t_ha"].isna()
            if miss_y.any():
                ck.add(
                    f"monitor_yield_available_{crop}",
                    False,
                    f"{int(miss_y.sum())} municipality-years of {crop} have observed area > 0 "
                    "but no declared yield (left NULL)",
                    int(miss_y.sum()),
                    severity="warn",
                )

    mun_blocks: list[pd.DataFrame] = []
    present_crops = sorted(df["crop"].unique().tolist())
    for crop in present_crops:
        spec = crops.get(crop, {})
        fs = spec.get("feedstock")
        g_spec: dict[str, float] | None = None
        basis: str | None = None
        if fs:
            fs_entry = feedstocks.get(fs)
            if fs_entry and "g" in fs_entry:
                g_spec = fs_entry["g"]
                basis = fs_entry.get("basis")
            elif ck is not None:
                ck.add(
                    f"monitor_residue_factor_{crop}",
                    False,
                    f"feedstock {fs!r} missing g ratio in conversion_factors.yaml (residue left NULL)",
                    fs,
                    severity="warn",
                )

        sub = df[df["crop"] == crop].reset_index(drop=True)
        base = pd.DataFrame({
            "geocode": sub["geocode"].astype("int64"),
            "year": sub["year"].astype("int64"),
            "crop": sub["crop"].astype(str),
        })

        # ---- PAM (declared) ----
        a_dec = sub["a_dec_ha"].to_numpy(dtype=float)
        p_dec = sub["prod_t"].to_numpy(dtype=float)
        mun_blocks.append(_metric_block(
            base, source="pam", metric="area", value_ref=a_dec, value_min=None, value_max=None,
            unit_of_measure="ha", residue_basis=None, rule="pam_declared",
        ))
        mun_blocks.append(_metric_block(
            base, source="pam", metric="production", value_ref=p_dec, value_min=None, value_max=None,
            unit_of_measure="t", residue_basis=None, rule="pam_declared",
        ))
        if g_spec is not None:
            mun_blocks.append(_metric_block(
                base, source="pam", metric="residue",
                value_ref=p_dec * float(g_spec["ref"]),
                value_min=p_dec * float(g_spec["min"]),
                value_max=p_dec * float(g_spec["max"]),
                unit_of_measure="t", residue_basis=basis, rule="production_x_residue_ratio",
            ))
        else:
            mun_blocks.append(_metric_block(
                base, source="pam", metric="residue",
                value_ref=np.full(len(base), np.nan), value_min=None, value_max=None,
                unit_of_measure="t", residue_basis=None, rule="production_x_residue_ratio",
            ))

        # ---- MapBiomas (observed) — never emitted for declared-only crops (obs_source == "none") ----
        if crop in obs_crops:
            sub_o = obs_yields[obs_yields["crop"] == crop].reset_index(drop=True)
            base_o = pd.DataFrame({
                "geocode": sub_o["geocode"].astype("int64"),
                "year": sub_o["year"].astype("int64"),
                "crop": sub_o["crop"].astype(str),
            })
            a_obs = sub_o["a_obs_ha"].to_numpy(dtype=float)
            yld = sub_o["yield_t_ha"].to_numpy(dtype=float)
            p_obs = np.where(np.isnan(a_obs) | np.isnan(yld), np.nan, a_obs * yld)
            mun_blocks.append(_metric_block(
                base_o, source="mapbiomas", metric="area", value_ref=a_obs, value_min=None, value_max=None,
                unit_of_measure="ha", residue_basis=None, rule="mapbiomas_zonal_sum",
            ))
            mun_blocks.append(_metric_block(
                base_o, source="mapbiomas", metric="production", value_ref=p_obs, value_min=None, value_max=None,
                unit_of_measure="t", residue_basis=None, rule="obs_area_x_dec_yield",
            ))
            if g_spec is not None:
                mun_blocks.append(_metric_block(
                    base_o, source="mapbiomas", metric="residue",
                    value_ref=p_obs * float(g_spec["ref"]),
                    value_min=p_obs * float(g_spec["min"]),
                    value_max=p_obs * float(g_spec["max"]),
                    unit_of_measure="t", residue_basis=basis, rule="production_x_residue_ratio",
                ))
            else:
                mun_blocks.append(_metric_block(
                    base_o, source="mapbiomas", metric="residue",
                    value_ref=np.full(len(base_o), np.nan), value_min=None, value_max=None,
                    unit_of_measure="t", residue_basis=None, rule="production_x_residue_ratio",
                ))

    mun_df = pd.concat(mun_blocks, ignore_index=True)
    mun_meta = attrs[["geocode", "cd_rgint", "uf"]].drop_duplicates("geocode").copy()
    mun_meta["geocode"] = mun_meta["geocode"].astype("int64")
    mun_joined = mun_df.merge(mun_meta, on="geocode", how="left")
    mun_joined["nation"] = "BR"

    # Municipality rows
    mun_out = mun_df.copy()
    mun_out["scale"] = "municipality"
    mun_out["unit"] = _unit_str(mun_out.pop("geocode"))
    mun_out["aggregation"] = "none"
    mun_out["spatial_unit"] = "municipality"
    mun_out = mun_out[BIOMASS_COLUMNS]

    frames = [mun_out]
    group_rest = ["year", "crop", "source", "metric", "unit_of_measure", "residue_basis", "rule"]
    for sc, key_col in (("rgint", "cd_rgint"), ("uf", "uf"), ("nation", "nation")):
        work = mun_joined.dropna(subset=[key_col]).copy()
        work["unit"] = _unit_str(work[key_col])
        agg = (
            work.groupby(["unit", *group_rest], dropna=False, observed=True, sort=True)[
                ["value_ref", "value_min", "value_max"]
            ]
            .sum(min_count=1)
            .reset_index()
        )
        agg["scale"] = sc
        agg["aggregation"] = "sum_of_municipal"
        agg["spatial_unit"] = sc
        frames.append(agg[BIOMASS_COLUMNS])

    out = pd.concat(frames, ignore_index=True)
    out = out.sort_values(["scale", "unit", "year", "crop", "source", "metric"], kind="stable").reset_index(drop=True)

    if ck is not None:
        check_biomass_by_unit(ck, out, area, crops)
    return out


def check_biomass_by_unit(
    ck: CheckLog,
    bio: pd.DataFrame,
    area: pd.DataFrame,
    crops: dict[str, dict[str, Any]],
) -> None:
    """Invariant checks for `biomass_by_unit` (sums, separation, residue bounds, provenance)."""
    key = ["year", "crop", "source", "metric"]
    val_cols = ["value_ref", "value_min", "value_max"]
    mun = bio[bio["scale"] == "municipality"]
    mun_tot = mun.groupby(key, observed=True, sort=True)[val_cols].sum(min_count=1)
    for sc in ("rgint", "uf", "nation"):
        sub = bio[bio["scale"] == sc]
        sc_tot = sub.groupby(key, observed=True, sort=True)[val_cols].sum(min_count=1).reindex(mun_tot.index)
        ok = True
        max_diff = 0.0
        for col in val_cols:
            a = mun_tot[col].to_numpy(dtype=float)
            b = sc_tot[col].to_numpy(dtype=float)
            close = np.isclose(a, b, rtol=1e-9, atol=1e-6, equal_nan=True)
            if not bool(close.all()):
                ok = False
            both = np.isfinite(a) & np.isfinite(b)
            if both.any():
                max_diff = max(max_diff, float(np.abs(a[both] - b[both]).max()))
        ck.add(
            f"monitor_biomass_sums_match_municipal_{sc}",
            ok,
            f"max |sum({sc}) - sum(municipal)| = {max_diff:.3e}",
            max_diff,
        )

    declared_only = set(area.loc[area["obs_source"] == "none", "crop"].astype(str).unique())
    leaked = bio[(bio["crop"].isin(declared_only)) & (bio["source"] == "mapbiomas")]
    ck.add(
        "monitor_biomass_sources_separate",
        leaked.empty,
        f"{len(leaked)} mapbiomas rows for declared-only crops {sorted(declared_only)}",
        len(leaked),
    )

    neg = 0
    for col in val_cols:
        s = bio[col].dropna()
        neg += int((s < -1e-12).sum())
    ck.add("monitor_biomass_non_negative", neg == 0, f"{neg} negative cells", neg)

    res = bio[bio["metric"] == "residue"]
    res_ok = res.dropna(subset=["value_ref", "value_min", "value_max"])
    bad_env = res_ok[
        (res_ok["value_min"] > res_ok["value_ref"] + 1e-9)
        | (res_ok["value_ref"] > res_ok["value_max"] + 1e-9)
    ]
    ck.add(
        "monitor_residue_envelope_ordered",
        bad_env.empty,
        f"{len(bad_env)} residue rows violate min <= ref <= max",
        len(bad_env),
    )

    no_ratio = [c for c, s in crops.items() if not s.get("feedstock")]
    bad_no_ratio = res[res["crop"].isin(no_ratio) & res[val_cols].notna().any(axis=1)]
    ck.add(
        "monitor_residue_null_for_no_ratio_crops",
        bad_no_ratio.empty,
        f"{len(bad_no_ratio)} non-null residue rows for {no_ratio}",
        len(bad_no_ratio),
    )

    res_non_null = res[res["value_ref"].notna()]
    bad_basis = res_non_null[~res_non_null["residue_basis"].isin(RESIDUE_BASES)]
    non_res_basis = bio[(bio["metric"] != "residue") & bio["residue_basis"].notna()]
    ck.add(
        "monitor_residue_basis_recorded",
        bad_basis.empty and non_res_basis.empty,
        f"{len(bad_basis)} residue rows missing/invalid basis; {len(non_res_basis)} non-residue rows with basis",
        int(len(bad_basis) + len(non_res_basis)),
    )

    bad_prov = bio[
        bio["spatial_unit"].isna()
        | ~bio["rule"].isin(ALLOWED_RULES)
        | ~bio["aggregation"].isin(ALLOWED_AGGREGATIONS)
    ]
    ck.add(
        "monitor_biomass_provenance_valid",
        bad_prov.empty,
        f"{len(bad_prov)} rows with missing or unknown provenance",
        len(bad_prov),
    )


def quantile_breaks(values) -> tuple[tuple[float, float, float, float], int]:
    """Four inner edges of five quantile classes over strictly positive values.

    Matches PILAR-2b `monitor_service._quantile_breaks` exactly: drop zeros and nulls, sort,
    and if fewer than 5 positive values remain return all NaN; otherwise
    `statistics.quantiles(pos, n=5, method="inclusive")`.
    """
    pos = sorted(float(v) for v in values if v is not None and not pd.isna(v) and float(v) > 0.0)
    n_pos = len(pos)
    if n_pos < 5:
        return (np.nan, np.nan, np.nan, np.nan), n_pos
    q = statistics.quantiles(pos, n=5, method="inclusive")
    return (float(q[0]), float(q[1]), float(q[2]), float(q[3])), n_pos


def map_breaks(
    biomass: pd.DataFrame,
    unit_ratios: pd.DataFrame | None = None,
    ck: CheckLog | None = None,
) -> pd.DataFrame:
    """Precomputed map class breaks (`quantile` for biomass metrics, `fixed` for ratio)."""
    rows: list[dict[str, Any]] = []
    sub = biomass[biomass["scale"].isin(MAP_SCALES)]
    for (sc, yr, crop, metric, source), g in sub.groupby(
        ["scale", "year", "crop", "metric", "source"], observed=True, sort=True
    ):
        edges, n_pos = quantile_breaks(g["value_ref"])
        rows.append({
            "scale": str(sc),
            "year": int(yr),
            "crop": str(crop),
            "metric": str(metric),
            "source": str(source),
            "classing": "quantile",
            "edge_1": edges[0],
            "edge_2": edges[1],
            "edge_3": edges[2],
            "edge_4": edges[3],
            "n_positive": n_pos,
            "spatial_unit": str(sc),
            "rule": str(g["rule"].iloc[0]),
        })

    if unit_ratios is not None and len(unit_ratios):
        ur = unit_ratios[unit_ratios["scale"].isin(MAP_SCALES)].copy()
        ur["crop"] = ur["crop"].astype(str)
        for (sc, yr, crop), g in ur.groupby(["scale", "year", "crop"], observed=True, sort=True):
            r = pd.to_numeric(g["ratio"], errors="coerce")
            n_pos = int((np.isfinite(r) & (r > 0)).sum())
            rows.append({
                "scale": str(sc),
                "year": int(yr),
                "crop": str(crop),
                "metric": "area",
                "source": "ratio",
                "classing": "fixed",
                "edge_1": RATIO_BREAKS[0],
                "edge_2": RATIO_BREAKS[1],
                "edge_3": RATIO_BREAKS[2],
                "edge_4": RATIO_BREAKS[3],
                "n_positive": n_pos,
                "spatial_unit": str(sc),
                "rule": "obs_over_dec",
            })

    out = pd.DataFrame(rows, columns=MAP_BREAKS_COLUMNS)
    if len(out):
        out = out.sort_values(
            ["scale", "year", "crop", "metric", "source"], kind="stable"
        ).reset_index(drop=True)

    if ck is not None:
        check_map_breaks(ck, out)
    return out


def check_map_breaks(ck: CheckLog, breaks: pd.DataFrame) -> None:
    """Invariant checks for `map_breaks`."""
    edge_cols = ["edge_1", "edge_2", "edge_3", "edge_4"]
    q = breaks[breaks["classing"] == "quantile"]
    with_edges = q[q["edge_1"].notna()]
    bad_mono = with_edges[
        (with_edges["edge_1"] <= 0)
        | (with_edges["edge_1"] > with_edges["edge_2"])
        | (with_edges["edge_2"] > with_edges["edge_3"])
        | (with_edges["edge_3"] > with_edges["edge_4"])
        | (with_edges["n_positive"] < 5)
    ]
    bad_null = q[(q["n_positive"] < 5) & q[edge_cols].notna().any(axis=1)]
    ck.add(
        "monitor_map_breaks_monotonic",
        bad_mono.empty and bad_null.empty,
        f"{len(bad_mono)} non-monotonic/underpopulated rows; {len(bad_null)} rows with edges when n_positive < 5",
        int(len(bad_mono) + len(bad_null)),
    )

    rat = breaks[breaks["source"] == "ratio"]
    bad_rat = rat[
        (rat["classing"] != "fixed")
        | (rat["metric"] != "area")
        | (rat["edge_1"] != RATIO_BREAKS[0])
        | (rat["edge_2"] != RATIO_BREAKS[1])
        | (rat["edge_3"] != RATIO_BREAKS[2])
        | (rat["edge_4"] != RATIO_BREAKS[3])
    ]
    ck.add(
        "monitor_map_breaks_ratio_fixed",
        bad_rat.empty,
        f"{len(bad_rat)} ratio break rows differ from fixed {list(RATIO_BREAKS)}",
        len(bad_rat),
    )


def source_coverage(
    area: pd.DataFrame,
    attrs: pd.DataFrame,
    biomass: pd.DataFrame,
    crops: dict[str, dict[str, Any]],
    ck: CheckLog | None = None,
) -> pd.DataFrame:
    """Per scale x year x crop x source_key: how many units have a value > 0 out of units_total.

    Counts only — no new quantities are computed. Matches compact database loading where zero
    and NULL both represent "zero or not reported".
    """
    mun_attrs = attrs[attrs["is_municipality"]].copy() if "is_municipality" in attrs else attrs.copy()
    unit_totals = {
        "municipality": int(mun_attrs["geocode"].nunique()),
        "rgint": int(mun_attrs["cd_rgint"].dropna().nunique()),
        "uf": int(mun_attrs["uf"].dropna().nunique()),
        "nation": 1,
    }

    years = sorted(int(y) for y in area["year"].unique())
    area_crops = set(area["crop"].astype(str).unique())
    ordered_crops = [c for c in crops if c in area_crops] + sorted(area_crops - set(crops))

    def _counts_from_biomass(source: str, metric: str) -> dict[tuple[str, int, str], int]:
        sel = biomass[(biomass["source"] == source) & (biomass["metric"] == metric) & (biomass["value_ref"] > 0)]
        if sel.empty:
            return {}
        g = sel.groupby(["scale", "year", "crop"], observed=True)["unit"].nunique()
        return {(str(sc), int(yr), str(cr)): int(v) for (sc, yr, cr), v in g.items()}

    counts: dict[str, dict[tuple[str, int, str], int]] = {
        "mapbiomas_area": _counts_from_biomass("mapbiomas", "area"),
        "pam_planted": _counts_from_biomass("pam", "area"),
        "pam_production": _counts_from_biomass("pam", "production"),
        "residue": _counts_from_biomass("pam", "residue"),
        "pam_harvested": {},
    }

    if "a_harv_ha" in area.columns:
        harv = area[["geocode", "year", "crop", "a_harv_ha"]].copy()
        harv["crop"] = harv["crop"].astype(str)
        harv = harv.merge(
            mun_attrs[["geocode", "cd_rgint", "uf"]].drop_duplicates("geocode"),
            on="geocode",
            how="left",
        )
        harv["nation"] = "BR"
        for sc, key_col in (("municipality", "geocode"), ("rgint", "cd_rgint"), ("uf", "uf"), ("nation", "nation")):
            w = harv.dropna(subset=[key_col])
            s = w.groupby([key_col, "year", "crop"], observed=True)["a_harv_ha"].sum(min_count=1)
            pos = s[s > 0].reset_index()
            if not pos.empty:
                c = pos.groupby(["year", "crop"], observed=True)[key_col].nunique()
                for (yr, cr), v in c.items():
                    counts["pam_harvested"][(sc, int(yr), str(cr))] = int(v)

    source_rules = {
        "mapbiomas_area": "mapbiomas_zonal_sum",
        "pam_planted": "pam_declared",
        "pam_harvested": "pam_declared",
        "pam_production": "pam_declared",
        "residue": "production_x_residue_ratio",
    }

    rows: list[dict[str, Any]] = []
    for sc in SCALES:
        total = unit_totals[sc]
        for yr in years:
            for crop in ordered_crops:
                spec = crops.get(crop, {})
                has_mb_class = bool(spec.get("mapbiomas_class") or spec.get("mapbiomas_second_crop"))
                uses_second_crop = bool(spec.get("mapbiomas_second_crop"))
                has_feedstock = bool(spec.get("feedstock"))
                for sk in ("mapbiomas_area", "pam_planted", "pam_harvested", "pam_production", "residue"):
                    n_val = counts[sk].get((sc, yr, crop), 0)
                    note: str | None = None
                    if sk == "mapbiomas_area":
                        if not has_mb_class:
                            note = "no_class"
                        elif uses_second_crop and yr >= 2025 and n_val == 0:
                            note = "ends_2024_second_crop_raster"
                    elif sk == "residue" and not has_feedstock:
                        note = "no_residue_ratio"
                    rows.append({
                        "scale": sc,
                        "year": yr,
                        "crop": crop,
                        "source_key": sk,
                        "units_with_value": int(n_val),
                        "units_total": total,
                        "modelled": False,
                        "note_key": note,
                        "spatial_unit": sc,
                        "rule": source_rules[sk],
                    })

    out = pd.DataFrame(rows, columns=SOURCE_COVERAGE_COLUMNS)
    if ck is not None:
        check_source_coverage(ck, out, crops)
    return out


def check_source_coverage(
    ck: CheckLog,
    cov: pd.DataFrame,
    crops: dict[str, dict[str, Any]],
) -> None:
    """Invariant checks for `source_coverage`."""
    bad_bounds = cov[(cov["units_with_value"] < 0) | (cov["units_with_value"] > cov["units_total"])]
    ck.add(
        "monitor_source_coverage_bounds",
        bad_bounds.empty,
        f"{len(bad_bounds)} rows outside [0, units_total]",
        len(bad_bounds),
    )

    no_ratio = [c for c, s in crops.items() if not s.get("feedstock")]
    res_nr = cov[(cov["source_key"] == "residue") & cov["crop"].isin(no_ratio)]
    bad_nr = res_nr[(res_nr["units_with_value"] != 0) | (res_nr["note_key"] != "no_residue_ratio")]
    ck.add(
        "monitor_source_coverage_no_ratio_notes",
        bad_nr.empty,
        f"{len(bad_nr)} rows for {no_ratio} missing no_residue_ratio or non-zero",
        len(bad_nr),
    )

    no_cls = [c for c, s in crops.items() if not (s.get("mapbiomas_class") or s.get("mapbiomas_second_crop"))]
    mb_nc = cov[(cov["source_key"] == "mapbiomas_area") & cov["crop"].isin(no_cls)]
    bad_nc = mb_nc[(mb_nc["units_with_value"] != 0) | (mb_nc["note_key"] != "no_class")]
    ck.add(
        "monitor_source_coverage_no_class_notes",
        bad_nc.empty,
        f"{len(bad_nc)} rows for {no_cls} missing no_class or non-zero",
        len(bad_nc),
    )


def stage_group(stage: str) -> str:
    """Resolve a pipeline stage name to its explicit Monitor group; never fall back to a default."""
    if stage not in STAGE_GROUP:
        raise ValueError(f"Unknown check stage {stage!r}: add it to monitor.STAGE_GROUP")
    return STAGE_GROUP[stage]


def collect_check_logs(logs_dir: Path) -> pd.DataFrame | None:
    """Read `checks_*.json` files in `logs_dir` into a flat table for `bbp.checks`.

    Raises ValueError if any log contains a stage not listed in `STAGE_GROUP`.
    """
    if not logs_dir.exists():
        return None
    paths = sorted(logs_dir.glob("checks_*.json"))
    if not paths:
        return None
    rows: list[dict[str, Any]] = []
    for p in paths:
        data = json.loads(p.read_text(encoding="utf-8"))
        st = str(data["stage"])
        grp = stage_group(st)
        for c in data.get("checks") or []:
            val = c.get("value")
            rows.append({
                "stage": st,
                "group": grp,
                "name": str(c["name"]),
                "passed": bool(c["passed"]),
                "severity": str(c.get("severity", "error")),
                "detail": str(c.get("detail") or ""),
                "value": None if val is None else json.dumps(val, ensure_ascii=False, sort_keys=True),
            })
    cols = ["stage", "group", "name", "passed", "severity", "detail", "value"]
    return pd.DataFrame(rows, columns=cols)


def _is_bare_personal_name(name: str) -> bool:
    """Heuristic: 2-5 alphabetic tokens with no digits and no company/project/facility keyword."""
    cleaned = re.sub(r"[^\w\sÀ-ÿ/-]", " ", name).strip()
    if not cleaned or any(ch.isdigit() for ch in cleaned):
        return False
    tokens = [t for t in cleaned.split() if t]
    if not (2 <= len(tokens) <= 5):
        return False
    # Normalize basic ASCII uppercase for keyword lookup
    import unicodedata

    norm_tokens = [
        unicodedata.normalize("NFKD", t).encode("ascii", "ignore").decode().upper()
        for t in tokens
    ]
    if any(t in _ENTITY_WORDS for t in norm_tokens):
        return False
    non_preps = [t for t in norm_tokens if t not in _NAME_PREPS]
    return len(non_preps) >= 2 and all(t.isalpha() and len(t) >= 2 for t in non_preps)


def audit_plant_person_names(
    plants: pd.DataFrame,
    families: tuple[str, ...] = ("biomass_power", "biogas"),
    max_examples: int = 5,
    by_col: str = "family",
) -> dict[str, dict[str, Any]]:
    """Count plant names resembling personal names (CPF, MEI, bare person name) per group.

    Does NOT drop any rows; returns counts and examples for human review.
    """
    report: dict[str, dict[str, Any]] = {}
    if by_col not in plants.columns:
        return report
    for grp in families:
        sub = plants[plants[by_col].astype(str) == grp]
        cpf_hits, mei_hits, bare_hits = [], [], []
        for raw in sub["name"].dropna().astype(str):
            s = raw.strip()
            if not s:
                continue
            if _CPF_RE.search(s):
                cpf_hits.append(s)
            elif _MEI_RE.search(s):
                mei_hits.append(s)
            elif _is_bare_personal_name(s):
                bare_hits.append(s)
        examples = (cpf_hits + mei_hits + bare_hits)[:max_examples]
        report[grp] = {
            "total": int(len(sub)),
            "cpf": len(cpf_hits),
            "mei": len(mei_hits),
            "bare_personal_name": len(bare_hits),
            "examples": examples,
        }
    return report
