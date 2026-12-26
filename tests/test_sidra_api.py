"""SIDRA API records -> web-export layout -> parser: values, units and names survive (no network)."""

import csv

from bbp.ingest.sidra import read_table, stale_preliminary
from bbp.ingest.sidra_api import to_export_rows


def _rec(code, var, year, prod, unit, v, name="A - RO"):
    return {"D1C": code, "D1N": name, "D2N": var, "D3N": year, "D4N": prod, "MN": unit, "V": v}


def _write(path, rows):
    with open(path, "w", encoding="utf-8-sig", newline="") as fh:
        csv.writer(fh).writerows(rows)
    return path


def test_products_with_one_unit_put_it_in_the_variable(tmp_path):
    recs = [_rec("1100015", "Efetivo dos rebanhos", y, p, "Cabeças", v)
            for y, p, v in (("2024", "Bovino", "10"), ("2024", "Suíno - total", "-"),
                            ("2025", "Bovino", "12"), ("2025", "Suíno - total", "X"))]
    path = _write(tmp_path / "t3939.csv", to_export_rows(recs, "Tabela 3939", True))
    df, meta = read_table(3939, [path])
    assert set(df["variable_raw"]) == {"Efetivo dos rebanhos (Cabeças)"}
    cell = df[(df["year"] == 2025) & (df["product"] == "Bovino")]
    assert cell["value"].item() == 12 and set(df["name"]) == {"A (RO)"}
    assert df.loc[(df["year"] == 2024) & (df["product"] == "Suíno - total"), "flag"].item() == "zero"
    assert df.loc[(df["year"] == 2025) & (df["product"] == "Suíno - total"), "flag"].item() == "suppressed"
    assert stale_preliminary(df, meta["file_years"]) == {}


def test_products_with_their_own_units_carry_them(tmp_path):
    recs = [_rec("1100015", "Produção de origem animal", "2024", "Leite", "Mil litros", "5"),
            _rec("1100015", "Produção de origem animal", "2024", "Mel de abelha", "Quilogramas", "7")]
    path = _write(tmp_path / "t74.csv", to_export_rows(recs, "Tabela 74", True))
    df, _ = read_table(74, [path])
    assert set(df["product"]) == {"Leite (Mil litros)", "Mel de abelha (Quilogramas)"}
    assert df.set_index("product").loc["Leite (Mil litros)", "unit"] == "Mil litros"


def test_table_without_classification(tmp_path):
    recs = [{"D1C": c, "D1N": "B - SP", "D2N": "Vacas ordenhadas", "D3N": y, "MN": "Cabeças", "V": v}
            for c, y, v in (("3500105", "2024", "2139"), ("3500105", "2025", "2000"), ("3500204", "2024", "..."))]
    path = _write(tmp_path / "t94.csv", to_export_rows(recs, "Tabela 94", False))
    df, _ = read_table(94, [path])
    assert len(df) == 4                                   # 2 municipalities x 2 years; the missing cell is empty
    assert df.loc[(df["geocode"] == 3500105) & (df["year"] == 2024), "value"].item() == 2139
    assert set(df["product"]) == {"Vacas ordenhadas (Cabeças)"}
