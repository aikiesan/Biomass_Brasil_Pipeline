"""Harmonise municipal codes across sources and build Minimum Comparable Areas (AMC)."""

from __future__ import annotations

import pandas as pd


def build_amc(geocodes: pd.Series, changes: list[dict]) -> pd.DataFrame:
    """Union-find over (new municipality, parents). amc_id = smallest geocode in the group."""
    parent: dict[int, int] = {int(g): int(g) for g in geocodes}

    def find(x: int) -> int:
        while parent[x] != x:
            parent[x] = parent[parent[x]]
            x = parent[x]
        return x

    def union(a: int, b: int) -> None:
        ra, rb = find(a), find(b)
        if ra != rb:
            parent[max(ra, rb)] = min(ra, rb)

    for ch in changes:
        for p in ch["parents"]:
            union(int(ch["code"]), int(p))
    out = pd.DataFrame({"geocode": list(parent)})
    out["amc_id"] = [find(g) for g in out["geocode"]]
    out["amc_size"] = out.groupby("amc_id")["geocode"].transform("size")
    return out


# flags of a PAM cell that hold no statistics: "...", ".." and a blank cell. "-" (a true zero) and "X"
# (suppressed: a value exists) are records.
NO_RECORD_FLAGS = ("not_available", "not_applicable", "empty")


def first_record_year(pam: pd.DataFrame) -> pd.Series:
    """First year in which a municipality has any record (see NO_RECORD_FLAGS) in PAM 5457."""
    rec = pam[(pam["table"] == 5457) & ~pam["flag"].isin(NO_RECORD_FLAGS)]
    return rec.groupby("geocode")["year"].min()


def data_gaps(pam: pd.DataFrame) -> pd.DataFrame:
    """(geocode, year) where no PAM 5457 cell is a record (NO_RECORD_FLAGS): no statistics that year.

    This includes municipalities not yet installed, but also published gaps
    (e.g. whole-municipality '...' blocks), so it is a report, not a mesh rule.
    """
    t = pam[pam["table"] == 5457]
    na = t.assign(na=t["flag"].isin(NO_RECORD_FLAGS)).groupby(["geocode", "year"])["na"].all()
    return na[na].reset_index()[["geocode", "year"]]


def check_changes_against_mesh(changes: list[dict], mesh: pd.DataFrame) -> list[str]:
    """Return a list of problems (empty = all codes and names match the mesh)."""
    names = dict(zip(mesh["geocode"], mesh["name"], strict=True))
    ufs = dict(zip(mesh["geocode"], mesh["uf"], strict=True))
    problems = []
    for ch in changes:
        code = int(ch["code"])
        if code not in names:
            problems.append(f"{code} ({ch['name']}) not in mesh")
            continue
        if names[code] != ch["name"] or ufs[code] != ch["uf"]:
            problems.append(f"{code}: config says {ch['name']}/{ch['uf']}, mesh says {names[code]}/{ufs[code]}")
        for p in ch["parents"]:
            if int(p) not in names:
                problems.append(f"parent {p} of {code} not in mesh")
    return problems


def mesh_mismatch_flags(years: list[int], changes: list[dict], first_year: dict[int, int]) -> pd.DataFrame:
    """(geocode, year) pairs where PAM and MapBiomas use different boundaries.

    Before a new municipality's first PAM year, its area is reported inside its
    parents in PAM but separately in MapBiomas: the new municipality and all its
    parents are flagged for those years.
    """
    rows = []
    for ch in changes:
        fy = first_year.get(int(ch["code"])) or ch.get("first_pam_year") or ch["installed"]
        for y in years:
            if y < int(fy):
                for g in [ch["code"], *ch["parents"]]:
                    rows.append((int(g), y))
    return pd.DataFrame(rows, columns=["geocode", "year"]).drop_duplicates()


def in_mismatch(df: pd.DataFrame, mismatch: pd.DataFrame | None) -> pd.Series:
    """True for the rows of `df` whose (geocode, year) is in the table of `mesh_mismatch_flags`."""
    if mismatch is None or mismatch.empty:
        return pd.Series(False, index=df.index)
    pairs = pd.MultiIndex.from_frame(mismatch[["geocode", "year"]].astype("int64"))
    return pd.Series(pd.MultiIndex.from_frame(df[["geocode", "year"]].astype("int64")).isin(pairs), index=df.index)


def livestock(tables: dict[str, pd.DataFrame], specs: dict[str, dict], years: list[int]) -> pd.DataFrame:
    """The IBGE PPM tables as one long table, one row per municipality x year x product.

    The production value (R$) is left out. So are the products of `expected_empty`: IBGE's fish total, filled only
    in some years, would count the species twice. `subset_of` names the total that already contains the product.
    """
    parts = []
    for t, df in tables.items():
        spec = specs[t]
        d = df[(df["variable"].astype(str) != "value_thousand_brl") & df["year"].isin(years)
               & ~df["product"].astype(str).isin(spec.get("expected_empty", []))]
        subset = {p: s["total"] for s in spec.get("subsets", []) for p in s["parts"]}
        product, unit = d["product"].astype(str), d["unit"].astype("object")
        # "Leite (Mil litros)" -> "Leite": the unit has its own column
        plain = [p[: -len(f" ({u})")] if isinstance(u, str) and p.endswith(f" ({u})") else p
                 for p, u in zip(product, unit, strict=True)]
        parts.append(pd.DataFrame({
            "geocode": d["geocode"].to_numpy(), "year": d["year"].to_numpy(), "sidra_table": int(t),
            "product": plain, "subset_of": product.map(subset).to_numpy(), "unit": unit.to_numpy(),
            "value": d["value"].to_numpy(), "flag": d["flag"].astype(str).to_numpy(),
            "preliminary": d["preliminary"].to_numpy()}))
    out = pd.concat(parts, ignore_index=True)
    return out.sort_values(["sidra_table", "product", "geocode", "year"]).reset_index(drop=True)
