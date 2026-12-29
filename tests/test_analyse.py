import numpy as np
import pandas as pd
import pytest
from shapely.geometry import box

from bbp.analyse import maize2_area_share, mixed_model, model_frame, morans_i, queen_neighbours, random_forest


def _synthetic(n_mun=300, years=(2022, 2023), seed=1):
    """log-ratio = 0.5 * standardised crop_share + region effect + noise."""
    rng = np.random.default_rng(seed)
    mun = pd.DataFrame({"geocode": np.arange(1, n_mun + 1) + 1_100_000, "cd_rgint": rng.integers(1, 21, n_mun),
                        "dominant_biome": rng.choice(["Cerrado", "Amazônia"], n_mun),
                        "log_mun_area_ha": rng.normal(10, 1, n_mun)})
    region = rng.normal(0, 0.3, 21)
    rows = []
    for y in years:
        cs = rng.uniform(0, 0.6, n_mun)
        lr = 0.5 * (cs - 0.3) / 0.173 + region[mun["cd_rgint"]] + rng.normal(0, 0.2, n_mun)
        rows.append(pd.DataFrame({"geocode": mun["geocode"], "year": y, "crop_share": cs, "log_ratio": lr}))
    obs = pd.concat(rows, ignore_index=True)
    units = obs.assign(scale="municipality", unit=obs["geocode"].astype(str), crop="soybean")
    pred = obs.drop(columns="log_ratio").merge(mun, on="geocode").assign(
        maize2_area_share=0.2, irrigated_share=0.0, created_after_start=False, uf="MT")
    return units, pred


def test_model_frame_keeps_complete_cases_and_drops_constant_predictors():
    units, pred = _synthetic()
    units.loc[0, "log_ratio"] = np.nan
    df = model_frame(units, pred, None, [2022, 2023], "soybean")
    assert len(df) == 599
    assert "crop_share" in df.attrs["numeric"] and "border_share_1km" not in df.attrs["numeric"]


def test_mixed_model_recovers_the_effect_and_the_region_variance():
    units, pred = _synthetic()
    df = model_frame(units, pred, None, [2022, 2023], "soybean")
    df.attrs["numeric"] = ["crop_share", "log_mun_area_ha"]
    coefs, stats, resid = mixed_model(df)
    est = coefs.set_index("term").loc["crop_share", "estimate"]
    assert est == pytest.approx(0.5, abs=0.05)                       # per SD of crop share
    # simulated: fixed 0.25 (0.5²), region 0.09 (0.3²), residual 0.04 (0.2²) -> 0.09 / 0.38 ≈ 0.24
    assert stats["region_variance_share"] == pytest.approx(0.24, abs=0.08)
    assert stats["r2_conditional"] > stats["r2_marginal"] > 0.3
    assert len(resid) == len(df)


def test_mixed_model_falls_back_to_clustered_ols_when_regions_carry_no_variance():
    units, pred = _synthetic()
    pred["cd_rgint"] = 1                                               # one region: no region variance
    df = model_frame(units, pred, None, [2022, 2023], "soybean")
    df.attrs["numeric"] = ["crop_share"]
    coefs, stats, _ = mixed_model(df)
    assert stats["model"].startswith(("mixed", "OLS"))
    assert np.isfinite(coefs.set_index("term").loc["crop_share", "std_error"])


def test_random_forest_is_grouped_and_ranks_the_true_driver_first():
    units, pred = _synthetic()
    df = model_frame(units, pred, None, [2022, 2023], "soybean")
    df.attrs["numeric"] = ["crop_share", "log_mun_area_ha"]
    imp, stats = random_forest(df)
    assert imp.iloc[0]["predictor"] == "crop_share"
    assert "dominant_biome" in set(imp["predictor"])                 # dummies folded into one predictor
    assert len(stats["rf_r2_folds"]) == 5


def test_morans_i_sign():
    cells = {i * 10 + j: box(j, i, j + 1, i + 1) for i in range(10) for j in range(10)}
    geom = pd.Series(cells)
    nb = queen_neighbours(geom)
    assert len(nb[0]) == 3 and len(nb[55]) == 8
    clustered = pd.Series({c: float(c % 10 < 5) for c in cells})        # left half vs right half
    checker = pd.Series({c: float((c // 10 + c % 10) % 2) for c in cells})
    assert morans_i(clustered, nb, 199)["morans_i"] > 0.5
    assert morans_i(clustered, nb, 199)["p_value"] < 0.05
    assert morans_i(checker, nb, 199)["morans_i"] < 0


def test_a_predictor_can_be_left_out_of_one_crop():
    units, pred = _synthetic()
    pred["border_share_1km"] = np.where(pred.index < 50, np.nan, np.linspace(0, 1, len(pred)))
    with_it = model_frame(units, pred, None, [2022, 2023], "soybean")
    without = model_frame(units, pred, None, [2022, 2023], "soybean", ["border_share_1km"])
    assert "border_share_1km" in with_it.attrs["numeric"] and len(with_it) == 550
    assert "border_share_1km" not in without.attrs["numeric"] and len(without) == 600   # nobody dropped for it


def test_the_paper_refits_h2_and_leaves_the_border_share_out_of_second_season_corn():
    from bbp.config import load_config

    cfg = load_config(profile="paper")
    assert cfg.section("analyse")["without_predictors"] == {"corn_2nd": ["border_share_1km", "maize2_area_share"]}
    assert cfg.section("analyse")["min_observations"] == 200           # merged over pipeline.yaml, not replaced
    imported = {f for run in cfg.section("imports")["runs"] for f in run["files"]}
    assert "predictors.parquet" in imported
    assert not {f for f in imported if f.startswith("h2_") or f == "checks_analyse.json"}


def _maize_case():
    area = pd.DataFrame([(1, 2023, "corn_2nd", 250.0), (1, 2023, "soybean", 400.0), (2, 2023, "corn_2nd", 0.0),
                         (3, 2023, "soybean", 90.0), (1, 2024, "corn_2nd", np.nan), (1, 2024, "soybean", 410.0)],
                        columns=["geocode", "year", "crop", "a_obs_ha"])
    pred = pd.DataFrame({"geocode": [3, 1, 2, 1], "year": [2023, 2023, 2023, 2024],
                         "mun_area_ha": [500.0, 1000.0, 2000.0, 1000.0]}, index=[7, 5, 3, 1])
    return area, pred


def test_maize_share_is_mapped_second_season_maize_over_municipal_area():
    area, pred = _maize_case()
    share = maize2_area_share(area, pred)
    assert share.loc[5] == pytest.approx(0.25)                        # 250 ha of 1000 ha
    assert share.loc[3] == 0 and share.loc[7] == 0                    # year mapped, no maize: 0, row or no row
    assert np.isnan(share.loc[1])                                     # 2024 not covered by the layer: missing, not 0


def test_maize_share_does_not_move_with_mapped_soybean():
    area, pred = _maize_case()
    more = area.assign(a_obs_ha=area["a_obs_ha"].where(area["crop"] != "soybean", area["a_obs_ha"] * 3))
    pd.testing.assert_series_equal(maize2_area_share(area, pred), maize2_area_share(more, pred))


@pytest.mark.parametrize("profile", [None, "paper"])
def test_the_model_of_second_season_corn_leaves_its_own_area_out(profile):
    from bbp.config import load_config

    without = load_config(profile=profile).section("analyse")["without_predictors"]["corn_2nd"]
    units, pred = _synthetic()
    pred["maize2_area_share"] = np.linspace(0, 0.5, len(pred))
    corn = model_frame(units.assign(crop="corn_2nd"), pred, None, [2022, 2023], "corn_2nd", without)
    soy = model_frame(units, pred, None, [2022, 2023], "soybean")
    assert "maize2_area_share" not in corn.attrs["numeric"] and "maize2_area_share" in soy.attrs["numeric"]
