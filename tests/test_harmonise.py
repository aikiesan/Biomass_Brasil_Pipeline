import pandas as pd

from bbp.harmonise import (
    build_amc,
    check_changes_against_mesh,
    data_gaps,
    first_record_year,
    mesh_mismatch_flags,
)

CHANGES = [
    {"code": 5006275, "name": "Paraíso das Águas", "uf": "MS", "parents": [5000203, 5002951, 5003256], "installed": 2013},
    {"code": 5101837, "name": "Boa Esperança do Norte", "uf": "MT", "parents": [5107925, 5106240], "installed": 2025},
]
CODES = pd.Series([5000203, 5002951, 5003256, 5006275, 5107925, 5106240, 5101837, 3550308])


def test_amc_groups():
    amc = build_amc(CODES, CHANGES).set_index("geocode")
    assert amc.loc[5006275, "amc_id"] == 5000203 and amc.loc[5006275, "amc_size"] == 4
    assert amc.loc[5101837, "amc_id"] == 5101837 and amc.loc[5106240, "amc_id"] == 5101837
    assert amc.loc[3550308, "amc_size"] == 1


def test_mismatch_years():
    m = mesh_mismatch_flags([2012, 2013, 2024], CHANGES, {5006275: 2013})
    pairs = set(map(tuple, m.to_numpy()))
    assert (5006275, 2012) in pairs and (5003256, 2012) in pairs
    assert (5006275, 2013) not in pairs
    assert (5107925, 2024) in pairs  # Boa Esperança do Norte only reported from 2025


def test_changes_checked_against_mesh():
    mesh = pd.DataFrame({"geocode": CODES, "name": ["a", "b", "c", "Paraíso das Águas", "e", "f", "Boa Esperança", "SP"],
                         "uf": ["MS", "MS", "MS", "MS", "MT", "MT", "MT", "SP"]})
    problems = check_changes_against_mesh(CHANGES, mesh)
    assert len(problems) == 1 and "5101837" in problems[0]


def test_only_real_records_give_a_first_year():
    flags = {2021: "not_available", 2022: "empty", 2023: "not_applicable", 2024: "zero", 2025: "ok"}
    pam = pd.DataFrame({"table": 5457, "geocode": 5101837, "year": list(flags), "flag": list(flags.values())})
    assert first_record_year(pam).loc[5101837] == 2024
    assert data_gaps(pam)["year"].tolist() == [2021, 2022, 2023]


def _ppm(product, unit, value, variable="Produção", year=2024, geocode=1):
    return {"geocode": geocode, "year": year, "product": product, "unit": unit, "value": value, "flag": "ok",
            "variable": variable, "preliminary": False}


def test_livestock_is_one_long_table_in_physical_units():
    from bbp.harmonise import livestock

    tables = {
        "74": pd.DataFrame([_ppm("Leite (Mil litros)", "Mil litros", 10),
                            _ppm("Leite", "Mil Reais", 99, "value_thousand_brl")]),
        "3939": pd.DataFrame([_ppm("Suíno - total", "Cabeças", 5), _ppm("Suíno - matrizes de suínos", "Cabeças", 2),
                              _ppm("Suíno - total", "Cabeças", 6, year=2025)]),
        "3940": pd.DataFrame([_ppm("Peixes (Quilogramas)", "Quilogramas", 7),
                              _ppm("Tilápia (Quilogramas)", "Quilogramas", 7),
                              _ppm("Outros (rã, siri)", None, 0)])}
    specs = {"74": {}, "3939": {"subsets": [{"total": "Suíno - total", "parts": ["Suíno - matrizes de suínos"]}]},
             "3940": {"expected_empty": ["Peixes", "Peixes (Quilogramas)"]}}
    out = livestock(tables, specs, [2023, 2024])
    # no R$, no fish total (it holds the species), no year outside the period; the unit is in its own column only
    assert out[["sidra_table", "product", "unit", "value"]].fillna("").values.tolist() == [
        [74, "Leite", "Mil litros", 10], [3939, "Suíno - matrizes de suínos", "Cabeças", 2],
        [3939, "Suíno - total", "Cabeças", 5], [3940, "Outros (rã, siri)", "", 0], [3940, "Tilápia", "Quilogramas", 7]]
    assert out.set_index("product")["subset_of"].dropna().to_dict() == {"Suíno - matrizes de suínos": "Suíno - total"}
