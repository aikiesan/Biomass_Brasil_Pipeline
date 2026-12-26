"""Tables of an earlier run, brought into this one (`bbp import-tables`).

The 30 m passes need the MapBiomas coverage rasters. When those are not on disk, the tables of a run that had
them can be reused: section `imports` of the configuration (config/profiles/paper.yaml) names each file with its
SHA-256, the run it comes from and the check logs of that run. Nothing is imported unless every file matches.

`data/interim/imported_tables.json` records what was imported; `publish` copies that record into the manifest for
every table that is still the imported one, so a release never presents an old table as computed by its own commit.
"""

from __future__ import annotations

import hashlib
import json
import logging
import shutil
from pathlib import Path
from typing import Any

import pandas as pd

from bbp.checks import CheckLog
from bbp.config import Config

log = logging.getLogger("bbp")

RECORD = "imported_tables.json"


def _sha256(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def _targets(cfg: Config, name: str) -> Path:
    folder = "logs" if name.startswith("checks_") else "processed"
    return cfg.data_dir / folder / name


def import_tables(cfg: Config, ck: CheckLog) -> dict[str, Any]:
    """Copy the configured files into the data folder after checking all of them; returns the record."""
    spec = cfg.section("imports")
    if not ck.add("imports_configured", bool(spec.get("runs")), "section `imports` of the configuration"):
        return {}
    root = cfg.raw_root / spec["dir"]
    todo = []
    for run in spec["runs"]:
        origin = {k: v for k, v in run.items() if k != "files"}
        for name, sha in run["files"].items():
            src = root / ("logs" if name.startswith("checks_") else "") / name
            found = src.is_file()
            actual = _sha256(src) if found else None
            ck.add(f"import_{name}", actual == sha,
                   f"run of {run['date']}" if actual == sha else ("SHA-256 differs" if found else f"missing: {src}"))
            todo.append((src, name, origin))
    if ck.failures:
        log.error("Nothing was imported.")
        return {}

    first, last = cfg.years[0], cfg.years[-1]
    record: dict[str, Any] = {}
    for src, name, origin in todo:
        dst = _targets(cfg, name)
        dst.parent.mkdir(parents=True, exist_ok=True)
        entry = {**origin, "source_sha256": _sha256(src)}
        df = pd.read_parquet(src) if src.suffix == ".parquet" else None
        if df is not None and "year" in df and not df["year"].between(first, last).all():
            keep = df["year"].between(first, last)
            df[keep].reset_index(drop=True).to_parquet(dst, index=False)
            entry["filtered"] = f"years {first}-{last}: {int(keep.sum())} of {len(df)} rows"
        else:
            shutil.copyfile(src, dst)
        record[name] = {**entry, "sha256": _sha256(dst)}
    path = cfg.out("interim", RECORD)
    path.write_text(json.dumps(record, indent=2, ensure_ascii=False, default=str), encoding="utf-8")
    ck.add("imports_written", True, f"{len(record)} files", len(record))
    return record


def imported(cfg: Config, name: str) -> dict[str, Any] | None:
    """The record of `name` if the file in the data folder is still the imported one, else None."""
    path = cfg.data_dir / "interim" / RECORD
    if not path.exists():
        return None
    entry = json.loads(path.read_text(encoding="utf-8")).get(name)
    file = _targets(cfg, name)
    if entry is None or not file.exists() or _sha256(file) != entry["sha256"]:
        return None
    return entry
