"""Build a versioned release folder: CSV tables, a GeoPackage, a manifest with checksums and a STAC catalogue."""

from __future__ import annotations

import datetime as dt
import hashlib
import json
import logging
import os
import platform
import shutil
import subprocess
import tempfile
from pathlib import Path

import pandas as pd

import bbp
from bbp.checks import CheckLog
from bbp.config import Config
from bbp.imports import imported
from bbp.monitor import is_sif_mask
from bbp.release import current_manifest_path

log = logging.getLogger("bbp")

TABLES = [
    "municipality_attributes", "crop_area", "agreement_by_scale", "unit_ratios_municipality", "unit_ratios_rgint",
    "unit_ratios_uf", "trend_units", "trend_agreement", "trend_by_magnitude", "landcover_change", "trend_landcover",
    "predictors", "n1_municipal", "source_vs_factor_effect", "rank_shift",
    "biomass_by_unit", "map_breaks", "source_coverage",
    "livestock", "sanitation", "sanitation_continuity",
    "h2_mixed_effects", "h2_model_fit", "h2_rf_importance", "h2_moran",
    "plants", "plants_biomethane_snapshots", "plants_register_match", "plants_source_crosscheck",
    "reach_units", "reach_hist", "reach_distance", "reach_competition", "reach_mills", "reach_aggregation_check",
    "reach_scale",
    "demo_typology", "demo_typology_k", "demo_mandate_targets", "demo_mandate_stock",
]


def sha256(path: Path, chunk: int = 1 << 20) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as fh:
        while block := fh.read(chunk):
            h.update(block)
    return h.hexdigest()


def _read_git_head(repo: Path) -> str | None:
    """Commit hash from .git files, without the git executable (e.g. inside Docker)."""
    git = repo / ".git"
    try:
        head = (git / "HEAD").read_text(encoding="utf-8").strip()
        if not head.startswith("ref: "):
            return head
        ref = head[5:]
        loose = git / ref
        if loose.exists():
            return loose.read_text(encoding="utf-8").strip()
        packed = git / "packed-refs"
        if packed.exists():
            for line in packed.read_text(encoding="utf-8").splitlines():
                if line.endswith(" " + ref):
                    return line.split()[0]
    except OSError:
        pass
    return None


def git_commit(repo: Path) -> str | None:
    if os.environ.get("BBP_GIT_COMMIT"):  # set explicitly (e.g. CI)
        return os.environ["BBP_GIT_COMMIT"]
    try:
        out = subprocess.run(["git", "rev-parse", "HEAD"], cwd=repo, capture_output=True, text=True, timeout=10)
        dirty = subprocess.run(["git", "status", "--porcelain"], cwd=repo, capture_output=True, text=True, timeout=10)
        if out.returncode == 0:
            return out.stdout.strip() + ("-dirty" if dirty.stdout.strip() else "")
    except (OSError, subprocess.SubprocessError):
        pass
    # no git executable (Docker image): read .git directly; cleanliness cannot be checked
    return _read_git_head(repo)


def _inputs(cfg: Config) -> list[Path]:
    from bbp.plants import source_paths

    paths = [p for _, p in cfg.input_files()]
    paths.extend(source_paths(cfg).values())
    for key in ("second_crop_tif_dir", "coverage_tif_dir"):
        if key in cfg.raw["inputs"] and (tif_dir := cfg.input_path(key)).is_dir():
            paths.extend(sorted(tif_dir.glob("*.tif")))
    return [p for p in paths if p.is_file()]


def _input_rel_key(path: Path, cfg: Config) -> str:
    for base in (cfg.raw_root, cfg.repo_root):
        if path.is_relative_to(base):
            return str(path.relative_to(base)).replace("\\", "/")
    return path.name


def publish(cfg: Config, ck: CheckLog) -> Path:
    stamp = dt.date.today().isoformat()
    release_root = cfg.data_dir / "release"
    release_root.mkdir(parents=True, exist_ok=True)
    rel = release_root / f"bbp_v{bbp.__version__}_{stamp}"
    try:
        rel.mkdir(exist_ok=False)
    except FileExistsError as exc:
        raise FileExistsError(
            f"Release folder already exists and will not be overwritten: {rel}. "
            "Bump the version, run on a new date, or move the existing folder first."
        ) from exc

    files = {}
    for name in TABLES:
        src = cfg.data_dir / "processed" / f"{name}.parquet"
        if not src.exists():
            ck.add(f"release_has_{name}", False, "table missing", severity="warn")
            continue
        df = pd.read_parquet(src)
        if name == "plants" and "name" in df:
            named = int(df.loc[is_sif_mask(df), "name"].notna().sum())
            if not ck.add("release_sif_names_blank", named == 0,
                          f"{named} MAPA SIF rows with a name" + ("; plants not written" if named else ""), named):
                continue
        dst = rel / f"{name}.csv.gz"
        df.to_csv(dst, index=False, compression="gzip")
        files[dst.name] = {"rows": len(df), "columns": list(df.columns), "sha256": sha256(dst)}
        if (origin := imported(cfg, src.name)) is not None:
            files[dst.name]["imported"] = origin

    gpkg = _municipal_layer(cfg, rel)
    if gpkg is not None:
        files[gpkg.name] = {"sha256": sha256(gpkg)}

    checks = {}
    for p in sorted((cfg.data_dir / "logs").glob("checks_*.json")):
        data = json.loads(p.read_text(encoding="utf-8"))
        checks[data["stage"]] = {
            "passed": sum(c["passed"] for c in data["checks"]),
            "failed": [c["name"] for c in data["checks"] if not c["passed"] and c["severity"] == "error"],
            "warnings": [c["name"] for c in data["checks"] if not c["passed"] and c["severity"] == "warn"],
        }
        if (origin := imported(cfg, p.name)) is not None:
            checks[data["stage"]]["imported"] = origin

    log.info("Hashing input files (MapBiomas rasters take a moment)...")
    manifest = {
        "pipeline": "Biomass Brasil Pipeline (bbp)",
        "version": bbp.__version__,
        "git_commit": git_commit(cfg.repo_root),
        "created": dt.datetime.now().isoformat(timespec="seconds"),
        "python": platform.python_version(),
        "years": [cfg.years[0], cfg.years[-1]],
        "config": cfg.raw,
        "inputs": {_input_rel_key(p, cfg): {"bytes": p.stat().st_size, "sha256": sha256(p)}
                   for p in _inputs(cfg)},
        "outputs": files,
        "checks": checks,
        "credits": {
            "MapBiomas": "Projeto MapBiomas — Collection 11 of the annual land use and land cover maps of Brazil and the "
                         "second-crop (beta) layer, accessed via mapbiomas.org.",
            "IBGE": "IBGE — Produção Agrícola Municipal (PAM), SIDRA tables 5457, 839, 1612, 1613; Pesquisa da Pecuária Municipal (PPM), tables 3939, 74, 94, 3940; Malha Municipal 2025.",
            "CP2b": "Conversion factors from the CP2b canonical parameter set (FAPESP 2024/01112-1).",
            "Ministério das Cidades": "SNIS — Sistema Nacional de Informações sobre Saneamento, série histórica "
                                      "(Consolidado por Município), 2008–2022; SINISA — Sistema Nacional de "
                                      "Informações em Saneamento Básico, waste and sewage modules, 2023–2024.",
        },
    }
    with open(rel / "manifest.json", "w", encoding="utf-8") as fh:
        json.dump(manifest, fh, indent=2, ensure_ascii=False, default=str)

    from bbp.stac import write_catalog

    write_catalog(cfg, rel, manifest, ck)

    # last, so data/release/manifest.json only ever names a release that was written completely
    current = current_manifest_path(cfg.data_dir)
    partial = current.with_suffix(".json.tmp")
    shutil.copyfile(rel / "manifest.json", partial)
    partial.replace(current)
    log.info("Release written to %s", rel)
    return rel


def _municipal_layer(cfg: Config, rel: Path) -> Path | None:
    """One GeoPackage layer with a wide summary for the latest year that has both sources."""
    import geopandas as gpd

    units = cfg.data_dir / "processed" / "unit_ratios_municipality.parquet"
    mesh = cfg.data_dir / "interim" / "municipalities_geom.parquet"
    if not (units.exists() and mesh.exists()):
        return None
    u = pd.read_parquet(units)
    year = int(u["year"].max())
    w = u[u["year"] == year].pivot_table(index="unit", columns="crop", values=["a_obs_ha", "a_dec_ha", "log_ratio"], observed=True)
    w.columns = [f"{v}_{c}" for v, c in w.columns]
    w.index = w.index.astype("int64")
    gdf = gpd.read_parquet(mesh).merge(w, left_on="geocode", right_index=True, how="left")
    gdf["year"] = year
    out = rel / f"bbp_municipal_{year}.gpkg"
    # GeoPackage is SQLite: write it on a local temp disk and copy, because SQLite
    # cannot lock files on some network/virtual file systems (e.g. mounted shares)
    with tempfile.TemporaryDirectory() as tmp:
        local = Path(tmp) / out.name
        gdf.to_file(local, driver="GPKG", layer=f"agreement_{year}")
        shutil.copyfile(local, out)
    return out
