"""IBGE SIDRA API -> a CSV in the layout of a SIDRA web export, so `sidra.read_table` reads it like any export.

    bbp sidra-export --years 2024 2025 --out <folder>       every table of the `sidra` section
    bbp sidra-export 3939 94 --years 2024 2025 --out <folder>

Used to re-export IBGE's previous year after its revision (exporting it together with the newest year,
so that it is no longer the newest year of its file). One file per table, `tabela<t>_<y0>_<y1>_api.csv`,
with a `.json` beside it: the request URLs, when they were made and how many values came back.

Layout written (one block per variable, as the web export):

    Variável - <name> (<unit>)                     unit here when every product shares it ...
    Nível,Cód.,Município,Ano x <classification>
    ,,,2024,,2025,                                 years over their product columns
    ,,,<product>,<product>,<product>,<product>     ... otherwise in the product: "Leite (Mil litros)"
    MU,1100015,Alta Floresta D'Oeste (RO),12,-,...

Tables without a classification (PPM 94) have no product row. Values keep the SIDRA symbols
(-, ..., .., X). The API is the same database as the web export; to check the layout, compare a year already held
from a web export (e.g. the newest year) after `bbp run ingest`.
"""

from __future__ import annotations

import csv
import datetime as dt
import gzip
import json
import logging
import os
import re
import time
import urllib.request
from collections.abc import Collection, Sequence
from pathlib import Path

log = logging.getLogger("bbp")

API = "https://apisidra.ibge.gov.br/values"
META = "https://servicodados.ibge.gov.br/api/v3/agregados/{table}/metadados"
# variables left out: percentages of the total (1000xxx) and yields (derived; dropped on ingest anyway)
SKIP_VARIABLE_NAMES = ("Rendimento médio",)
MAX_VALUES = 40_000           # the API refuses large requests (HTTP 400 near 50,000 values)
N_MUNICIPALITIES = 5_571


def _ssl() -> None:
    try:  # Windows certificate store (TLS-inspecting antivirus, e.g. Kaspersky)
        import truststore

        truststore.inject_into_ssl()
    except ImportError:
        pass


def get_json(url: str, retries: int = 4) -> object:
    for attempt in range(retries):
        try:
            req = urllib.request.Request(url, headers={"Accept-Encoding": "gzip", "User-Agent": "bbp"})
            with urllib.request.urlopen(req, timeout=180) as r:
                raw = r.read()
            if raw[:2] == b"\x1f\x8b":
                raw = gzip.decompress(raw)
            return json.loads(raw.decode("utf-8"))
        except Exception as exc:  # noqa: BLE001 - network: retry, then raise
            if attempt == retries - 1:
                raise RuntimeError(f"{url}: {exc}") from exc
            time.sleep(2 * (attempt + 1))
    raise AssertionError("unreachable")


def metadata(table: int) -> dict:
    return get_json(META.format(table=table))


def _variables(meta: dict) -> list[dict]:
    return [v for v in meta["variaveis"] if v["id"] < 1_000_000 and not v["nome"].startswith(SKIP_VARIABLE_NAMES)]


def _batches(items: list, size: int) -> list[list]:
    return [items[i:i + size] for i in range(0, len(items), size)] or [[]]


def check_complete(rows: list[dict], table: int, years: Sequence[int], variables: Collection[str],
                   products: Collection[str] | None) -> None:
    """Raise if the answers are not one full grid: every variable x product x year for the same municipalities.

    The API sends a symbol for a value it does not have, so an absent cell means a cut or failed answer. A
    municipality absent from the whole table has no row in SIDRA either; that is not an error here."""
    seen = [(r["D1C"], r["D3N"], r["D2N"], r["D4N"] if products is not None else "") for r in rows]
    codes = {s[0] for s in seen}
    want = {(y, v, p) for y in map(str, years) for v in variables for p in (products if products is not None else [""])}
    have = {s[1:] for s in seen}
    problems = []
    if not codes:
        problems.append("no values")
    if want - have:
        problems.append(f"absent (year, variable, product): {sorted(want - have)[:5]} ({len(want - have)})")
    if have - want:
        problems.append(f"not requested: {sorted(have - want)[:5]} ({len(have - want)})")
    if len(set(seen)) != len(seen):
        problems.append(f"{len(seen) - len(set(seen))} repeated cells")
    short = len(codes) * len(have) - len(set(seen))
    if short:
        problems.append(f"{short} cells absent for some of the {len(codes)} municipalities")
    if problems:
        raise RuntimeError(f"SIDRA table {table}: incomplete answer, nothing written: " + "; ".join(problems))


def fetch(table: int, years: Sequence[int], products: Collection[str] | None = None,
          variables: Collection[int] | None = None) -> tuple[list[dict], dict]:
    """Every municipal value of `table` for `years` (all variables or only the ids in `variables`; all products
    or only `products`).

    Returns (rows, provenance). Rows are the API records (D1C municipality, D2N variable, D4N product, MN unit,
    D3N year, V value)."""
    _ssl()
    meta = metadata(table)
    cls = meta["classificacoes"][0] if meta["classificacoes"] else None
    cats = [c for c in (cls["categorias"] if cls else []) if products is None or c["nome"] in products]
    unknown = sorted(set(products or []) - {c["nome"] for c in cats}) if cls else []
    if unknown:
        raise RuntimeError(f"SIDRA table {table}: products not in the table (renamed by IBGE?): {unknown}")
    chosen = [v for v in _variables(meta) if variables is None or v["id"] in variables]
    per_cat = len(years) * N_MUNICIPALITIES
    batches = _batches([str(c["id"]) for c in cats], max(1, MAX_VALUES // per_cat)) if cls else [[]]
    rows, urls = [], []
    for var in chosen:
        for batch in batches:
            c_part = f"/c{cls['id']}/{','.join(batch)}" if cls else ""
            url = f"{API}/t/{table}/n6/all/v/{var['id']}/p/{','.join(map(str, years))}{c_part}"
            data = get_json(url)
            rows.extend(data[1:])
            urls.append(url)
            log.info("SIDRA API %s v%s %s: %d values", table, var["id"], c_part or "-", len(data) - 1)
    check_complete(rows, table, years, [v["nome"] for v in chosen], [c["nome"] for c in cats] if cls else None)
    prov = {"table": table, "name": meta["nome"], "years": list(years), "fetched": dt.datetime.now().isoformat(timespec="seconds"),
            "values": len(rows), "requests": urls, "classification": cls["nome"] if cls else None}
    return rows, prov


def to_export_rows(rows: list[dict], table_name: str, has_products: bool) -> list[list[str]]:
    """API records -> rows of a SIDRA web export (see the module docstring)."""
    by_var: dict[str, list[dict]] = {}
    for r in rows:
        by_var.setdefault(r["D2N"], []).append(r)
    out: list[list[str]] = [[table_name]]
    for var, recs in by_var.items():
        years = sorted({r["D3N"] for r in recs})
        units = {r["MN"] for r in recs if r.get("MN")}
        unit_in_var = len(units) <= 1
        # the API leaves the unit out where a cell has no value: such a cell belongs to the product with a unit
        unit_of = {r["D4N"]: r["MN"] for r in recs if has_products and r.get("MN")}
        prods = list(dict.fromkeys((r["D4N"], r.get("MN") or unit_of.get(r["D4N"], "")) for r in recs)) if has_products else [(var, "")]
        label = {p: (p[0] if unit_in_var or not p[1] else f"{p[0]} ({p[1]})") for p in prods}
        out.append([f"Variável - {var}" + (f" ({next(iter(units))})" if unit_in_var and units else "")])
        out.append(["Nível", "Cód.", "Município", "Ano x Produto" if has_products else "Ano"])
        out.append(["", "", "", *[y if i == 0 else "" for y in years for i in range(len(prods))]])
        if has_products:
            out.append(["", "", "", *[label[p] for _ in years for p in prods]])
        cells: dict[tuple, str] = {}
        names: dict[str, str] = {}
        for r in recs:
            p = (r["D4N"], r.get("MN") or unit_of.get(r["D4N"], "")) if has_products else (var, "")
            cells[(r["D1C"], r["D3N"], p)] = r["V"]
            # as the web export: "Name (UF)", not "Name - UF"
            names[r["D1C"]] = re.sub(r" - ([A-Z]{2})$", lambda m: f" ({m.group(1)})", r["D1N"])
        for code in sorted(names):
            out.append(["MU", code, names[code], *[cells.get((code, y, p), "") for y in years for p in prods]])
        out.append([])
    out.append(["Fonte: IBGE - Sistema IBGE de Recuperação Automática - SIDRA (API apisidra.ibge.gov.br)"])
    return out


def export(table: int, years: Sequence[int], out_dir: Path, products: Collection[str] | None = None,
           variables: Collection[int] | None = None) -> Path:
    rows, prov = fetch(table, years, products, variables)
    meta_has_products = prov["classification"] is not None
    path = Path(out_dir) / f"tabela{table}_{min(years)}_{max(years)}_api.csv"
    path.parent.mkdir(parents=True, exist_ok=True)
    # written beside the target and renamed, so an interrupted export never leaves a cut CSV under the final name
    tmp = path.with_suffix(".csv.part")
    try:
        with open(tmp, "w", encoding="utf-8-sig", newline="") as fh:
            csv.writer(fh).writerows(to_export_rows(rows, f"Tabela {table} - {prov['name']}", meta_has_products))
        os.replace(tmp, path)
    finally:
        tmp.unlink(missing_ok=True)
    path.with_suffix(".json").write_text(json.dumps(prov, indent=2, ensure_ascii=False), encoding="utf-8")
    return path
