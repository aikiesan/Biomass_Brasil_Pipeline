import numpy as np
import pandas as pd
import pytest

from bbp.inventory import (
    FACTORS,
    factor_envelope,
    n1_table,
    national_n1,
    rank_shift,
    source_vs_factor_effect,
    yields_with_fallback,
)
from bbp.paper import source_effect_by_decile

SPEC = {"g": {"min": 1.0, "ref": 1.1, "max": 1.2}, "ts": {"min": 0.7, "ref": 0.8, "max": 0.9},
        "vs_ts": {"min": 0.8, "ref": 0.85, "max": 0.9}, "bmp": {"min": 150, "ref": 230, "max": 300}}


def test_units_nm3_per_t():
    # 1 t grain -> 1.1 t stover -> 0.88 t DM -> 0.748 t VS -> x 230 Nm3/t VS
    env = factor_envelope(SPEC)
    assert env["ref"] == pytest.approx(1.1 * 0.8 * 0.85 * 230)
    assert env["min"] < env["ref"] < env["max"]
    assert env["oat_bmp_min"] == pytest.approx(1.1 * 0.8 * 0.85 * 150)


def _area():
    return pd.DataFrame({
        "geocode": [1, 2, 3], "year": [2020] * 3, "crop": ["corn_2nd"] * 3,
        "a_obs_ha": [100.0, 50.0, 10.0], "a_dec_ha": [100.0, 40.0, 0.0],
        "prod_t": [500.0, 200.0, 0.0], "obs_source": ["mapbiomas_second_crop"] * 3,
    })


ATTRS = pd.DataFrame({"geocode": [1, 2, 3], "cd_rgint": [10, 10, 10], "uf": ["MT"] * 3})


def test_yield_fallback_to_region():
    y = yields_with_fallback(_area(), ATTRS, ["rgint", "uf", "nation"]).set_index("geocode")
    assert y.loc[1, "yield_t_ha"] == 5.0 and y.loc[1, "yield_source"] == "municipality"
    # municipality 3 has no declared area -> regional yield (700 t / 140 ha)
    assert y.loc[3, "yield_t_ha"] == pytest.approx(5.0) and y.loc[3, "yield_source"] == "rgint"


def test_n1_variants_differ_only_through_area():
    crops = {"corn_2nd": {"feedstock": "PALHA_MILHO"}}
    factors = {"feedstocks": {"PALHA_MILHO": SPEC}}
    n1 = n1_table(_area(), ATTRS, crops, factors, ["rgint", "uf", "nation"])
    w = n1.pivot_table(index="geocode", columns="variant", values="n1_ref_nm3", observed=True)
    ref = factor_envelope(SPEC)["ref"]
    assert w.loc[1, "dec"] == pytest.approx(w.loc[1, "obs"])          # same area -> same N1
    assert w.loc[2, "obs"] / w.loc[2, "dec"] == pytest.approx(50 / 40)  # ratio of areas
    assert w.loc[3, "dec"] == 0 and w.loc[3, "obs"] == pytest.approx(10 * 5.0 * ref)
    assert not np.isnan(w.values).any()


def test_municipal_comparisons_leave_out_changed_boundaries():
    codes = range(1, 25)
    n1 = pd.DataFrame([{"geocode": g, "year": 2020, "crop": "soybean", "variant": v, "activity_declared_only": False,
                        "n1_ref_nm3": 100.0 * g * (5 if v == "obs" and g == 24 else 1),
                        **{f"n1_{k}_nm3": 1.0 + k.endswith("max") for k in
                           ["min", "max", *(f"oat_{f}_{m}" for f in FACTORS for m in ("min", "max"))]}}
                       for g in codes for v in ("dec", "obs")])
    mism = pd.DataFrame({"geocode": [24], "year": [2020]})
    assert source_vs_factor_effect(n1).loc[0, ["n_both", "source_share_gt10pct"]].tolist() == [24, 1 / 24]
    kept = source_vs_factor_effect(n1, mism).iloc[0]
    assert kept["n_both"] == 23 and kept["source_share_gt10pct"] == 0 and kept["sum_obs_nm3"] == kept["sum_dec_nm3"]
    assert rank_shift(n1, mism).loc[0, "n_units"] == 23 and rank_shift(n1).loc[0, "n_units"] == 24
    dec = source_effect_by_decile(n1, [2020], mismatch=mism)
    assert dec["municipalities"].sum() == 23 and dec["p90_abs_log"].max() == 0
    assert source_effect_by_decile(n1, [2020])["p90_abs_log"].max() > 0
    # the same municipality in another year is compared
    assert source_vs_factor_effect(n1, mism.assign(year=2019)).loc[0, "n_both"] == 24


def test_national_ratio_pairs_the_cells():
    # 1, 2: both sources; 3: mapped, PAM has no value; 4: new municipality, inside its parent 1 in PAM until 2021
    area = pd.DataFrame({"geocode": [1, 2, 3, 4], "year": 2020, "crop": "corn_2nd",
                         "a_obs_ha": [100.0, 50.0, 30.0, 20.0], "a_dec_ha": [110.0, 40.0, np.nan, np.nan],
                         "prod_t": [550.0, 200.0, np.nan, np.nan], "obs_source": "mapbiomas_second_crop"})
    attrs = pd.DataFrame({"geocode": [1, 2, 3, 4], "cd_rgint": 10, "uf": "MT", "amc_id": [1, 2, 3, 1],
                          "created_after_start": [False, False, False, True]})
    mismatch = pd.DataFrame({"geocode": [1, 4], "year": [2020, 2020]})
    n1 = n1_table(area, attrs, {"corn_2nd": {"feedstock": "PALHA_MILHO"}}, {"feedstocks": {"PALHA_MILHO": SPEC}},
                  ["rgint", "uf", "nation"])
    ref = factor_envelope(SPEC)["ref"]
    t = national_n1(n1, area, attrs, mismatch).set_index("year").loc[2020]
    y = 750 / 150                                                  # yield of the region, for 3 and 4
    assert t["dec_nm3"] == pytest.approx(750 * ref)
    assert t["obs_nm3"] == pytest.approx((100 * 5 + 50 * 5 + 20 * y) * ref)   # 4 stays, 3 does not
    assert t["unpaired_cells"] == 1 and t["unpaired_obs_nm3"] == pytest.approx(30 * y * ref)
    # what is left out and what is kept is the whole table
    whole = n1[n1["variant"] == "obs"]["n1_ref_nm3"].sum()
    assert t["obs_nm3"] + t["unpaired_obs_nm3"] == pytest.approx(whole)
