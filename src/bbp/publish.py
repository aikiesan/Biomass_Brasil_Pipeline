"""Build a versioned release folder: CSV tables, a GeoPackage, a manifest with checksums and a STAC catalogue.

The release is built in a work folder and moved into place only when it is complete and no error check failed, in
an earlier stage or here. A run that stops leaves the current release as it was, and can be repeated the same day.
"""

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
import time
from dataclasses import asdict
from pathlib import Path

import pandas as pd

import bbp
from bbp.checks import CheckFailed, CheckLog, check_totals, read_check_logs, summarise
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
    final = release_root / f"bbp_v{bbp.__version__}_{stamp}"
    if final.exists() and _is_current(final, current_manifest_path(cfg.data_dir)):
        raise FileExistsError(
            f"Release folder already exists and will not be overwritten: {final}. "
            "Bump the version, run on a new date, or move the existing folder first."
        )
    logs = read_check_logs(cfg.data_dir / "logs")
    logs.pop("publish", None)                              # an older run's: this run's checks are in `ck`
    failed = [f"{stage}: {name}" for stage, checks in logs.items() for name in summarise(checks)["failed"]]
    if failed:
        raise CheckFailed(f"Nothing was published: {len(failed)} failed check(s) in the logs of the release "
                          f"({', '.join(failed)}). Fix them and run those stages again.")

    work = Path(tempfile.mkdtemp(prefix=".publish_", dir=release_root))
    try:
        rel = work / final.name                            # the STAC ids come from the folder name
        rel.mkdir()
        _build(cfg, ck, rel, logs)
        _promote(rel, final, current_manifest_path(cfg.data_dir))
    finally:
        shutil.rmtree(work, ignore_errors=True)
    log.info("Release written to %s", final)
    return final


def _is_current(folder: Path, current: Path) -> bool:
    """True when data/release/manifest.json is the copy of this folder's manifest."""
    own = folder / "manifest.json"
    return own.exists() and current.exists() and own.read_bytes() == current.read_bytes()


def _rename(src: Path, dst: Path, attempts: int = 5) -> None:
    for i in range(attempts):
        try:
            src.rename(dst)
            return
        except PermissionError:                            # Windows: a virus scanner may still hold a new file
            if i == attempts - 1:
                raise
            time.sleep(1)


def _promote(rel: Path, final: Path, current: Path) -> None:
    """Move the finished folder into place, then name it as the current release."""
    partial = current.with_suffix(".json.tmp")
    shutil.copyfile(rel / "manifest.json", partial)
    if final.exists():                                     # a run killed before it was named current: keep it aside
        aside = final.with_name(f"set_aside_{final.name}_{dt.datetime.now():%H%M%S}")
        _rename(final, aside)
        log.warning("%s was never made the current release; moved to %s", final.name, aside.name)
    _rename(rel, final)
    # last, so data/release/manifest.json only ever names a release that was written completely
    partial.replace(current)


def _build(cfg: Config, ck: CheckLog, rel: Path, logs: dict[str, list[dict]]) -> None:
    """Write every file of the release into `rel`; raises CheckFailed if one of its own checks fails."""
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

    ck.raise_if_failed()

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
        **_manifest_checks(cfg, ck, logs),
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
    from bbp.stac import write_catalog

    # The catalogue holds the manifest's SHA-256 and the manifest holds the catalogue's checks. So the catalogue is
    # written twice: the first one is checked, its checks go into the manifest, and the second one describes that
    # final manifest. The second must pass the same checks, but they are not counted again.
    _write_manifest(rel, manifest)
    write_catalog(cfg, rel, manifest, ck)
    ck.raise_if_failed()
    manifest.update(_manifest_checks(cfg, ck, logs))
    _write_manifest(rel, manifest)
    again = CheckLog("publish (final catalogue)")
    write_catalog(cfg, rel, manifest, again)
    again.raise_if_failed()


def _write_manifest(rel: Path, manifest: dict) -> None:
    with open(rel / "manifest.json", "w", encoding="utf-8") as fh:
        json.dump(manifest, fh, indent=2, ensure_ascii=False, default=str)


def _manifest_checks(cfg: Config, ck: CheckLog, logs: dict[str, list[dict]]) -> dict[str, dict]:
    """`checks` (per stage) and `check_totals`, with the checks of this publish run so far."""
    by_stage = {**logs, "publish": [asdict(c) for c in ck.checks]}
    checks = {}
    for stage in sorted(by_stage):
        s = summarise(by_stage[stage])
        checks[stage] = {k: s[k] for k in ("passed", "failed", "warnings")}
        if stage != "publish" and (origin := imported(cfg, f"checks_{stage}.json")) is not None:
            checks[stage]["imported"] = origin
    return {"checks": checks, "check_totals": check_totals(by_stage)}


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
