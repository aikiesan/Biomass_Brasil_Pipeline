"""The tool-paper figure set: source colour pair, palette validator, release metadata, the Monitor figure guard
and the numbers table (no source data)."""

import json

import numpy as np
import pytest

from bbp import figstyle as fs
from bbp import figures
from bbp.checks import CheckLog
from bbp.config import load_config


def test_paper_order_and_supplement():
    names = [figures.FIGURES[k][0] for k in figures.FIGURES]
    assert names == ["architecture", "study_area", "workflow", "monitor", "agreement", "source_vs_factors",
                     "distance_to_plants"]
    every = names + [v[0] for v in figures.SUPPLEMENT.values()]
    assert "typology_mandate" not in every and "sp_mills_catchments" not in every


def test_source_pair_survives_colour_blindness():
    for pal in (fs.SOURCE_COLORS, dict(enumerate(fs.source_classes()))):
        for vision, (d, a, b) in fs.palette_distances(pal).items():
            assert d >= 15.0, f"{vision}: {a}/{b} ΔE {d:.1f}"
    _, colors, _ = figures.ratio_classes()
    assert colors == fs.source_classes()
    assert colors[-1] == fs.SOURCE_COLORS["mapbiomas"] and colors[0] == fs.SOURCE_COLORS["pam"]


def test_validator_flags_identical_colours():
    d = fs.palette_distances({"x": "#336699", "y": "#336699", "z": "#cc6600"})
    assert d["normal"][0] == pytest.approx(0.0)


def test_release_goes_into_pdf_svg_png(tmp_path):
    import matplotlib.pyplot as plt  # noqa: F401
    from PIL import Image

    fs.setup()
    (tmp_path / "release").mkdir()
    (tmp_path / "release" / "manifest.json").write_text(json.dumps(
        {"version": "1.2.3", "git_commit": "abcdef1234567890", "created": "2026-12-09T10:00:00"}))
    tag = fs.release_tag(tmp_path)
    assert tag == "bbp 1.2.3 · abcdef123456 · 2026-12-09T10:00:00"
    cv = fs.Canvas(40, 20)
    cv.ax(5, 5, 30, 10).plot([0, 1], [0, 1])
    paths = cv.save(tmp_path / "out", "figX", ("pdf", "svg", "png", "tif"), 100, release=tag, title="Figure X")
    pdf = (tmp_path / "out" / "figX.pdf").read_bytes()
    assert b"abcdef123456" in pdf or "abcdef123456".encode("utf-16-be") in pdf     # Info strings may be UTF-16
    assert "abcdef123456" in (tmp_path / "out" / "figX.svg").read_text(encoding="utf-8")
    assert "abcdef123456" in Image.open(tmp_path / "out" / "figX.png").info.get("Description", "")
    assert all(p.stat().st_size > 0 for p in paths)


def _capture(folder, commit, synthetic=False):
    from PIL import Image

    folder.mkdir(parents=True, exist_ok=True)
    for name, size in (("a_series", (600, 500)), ("b_map", (1600, 1300)), ("c_colophon", (700, 400))):
        Image.fromarray(np.full((size[1], size[0], 3), 200, np.uint8)).save(folder / f"{name}.png")
    (folder / "capture.json").write_text(json.dumps(
        {"url": "https://example.org/en/map?scope=br", "release_label": "r", "git_commit": commit,
         "captured_at": "2026-12-09T10:00:00", "synthetic": synthetic, "fixtures": False}))


def _cfg(tmp_path, commit="abcdef1234567890"):
    cfg = load_config(profile="paper")
    assert cfg.data_dir == tmp_path
    (tmp_path / "release").mkdir(exist_ok=True)
    (tmp_path / "release" / "manifest.json").write_text(json.dumps({"version": "1", "git_commit": commit}))
    return cfg


def test_monitor_figure_needs_the_same_release(tmp_path, monkeypatch):
    import matplotlib.pyplot as plt

    fs.setup()
    monkeypatch.setenv("BBP_DATA_DIR", str(tmp_path))                        # the Docker image sets it, and it wins
    cfg = _cfg(tmp_path)
    data = figures._Data(cfg, CheckLog("figures"))
    ck = CheckLog("figures")
    assert figures.fig_monitor(cfg, ck, data) is None                        # nothing captured yet
    _capture(figures.monitor_dir(cfg), "0123456")
    assert figures.fig_monitor(cfg, ck, data) is None                        # another release
    _capture(figures.monitor_dir(cfg), "abcdef1", synthetic=True)
    assert figures.fig_monitor(cfg, ck, data) is None                        # synthetic
    _capture(figures.monitor_dir(cfg), "")
    assert figures.fig_monitor(cfg, ck, data) is None                        # no commit in the capture
    _capture(figures.monitor_dir(cfg), "abcdef1-dirty")
    assert figures.fig_monitor(cfg, ck, data) is None                        # the Monitor shows a dirty release
    _capture(figures.monitor_dir(cfg), "abcdef1")
    _cfg(tmp_path, "abcdef1234567890-dirty")
    assert figures.fig_monitor(cfg, ck, data) is None                        # the local release is dirty
    assert "fig4_clean_release" in {c.name for c in ck.failures}
    _cfg(tmp_path)
    cv = figures.fig_monitor(cfg, ck, data)
    assert cv is not None and cv.fw == pytest.approx(fs.FULL_W) and cv.fh <= fs.MAX_H
    assert {"series", "map", "colophon"} <= set(cv.panels)
    w = {k: b[2] - b[0] for k, b in cv.panels.items()}
    assert w["map"] > w["series"] and w["map"] > w["colophon"]               # the map is the main panel
    assert data.facts["fig4"]["git_commit"] == "abcdef1"
    plt.close(cv.fig)


def test_numbers_table(tmp_path):
    p = figures.write_figure_numbers(tmp_path, "bbp 1 · abc · now", {"fig05_agreement": (132.0, 140.2)},
                                     {"fig6": {"soybean": {"median_x": 1.1}}})
    text = p.read_text(encoding="utf-8")
    assert "bbp 1 · abc · now" in text and "| fig05_agreement | 132.0 | 140.2 |" in text
    assert "soybean · median_x" in text
    assert json.loads((tmp_path / "figure_numbers.json").read_text(encoding="utf-8"))["release"]


def test_checks_figure_uses_logged_numbers_only():
    cfg = load_config(profile="paper")
    counts = {"plants": {"checks": [{"name": "plants_biomethane_production_notation", "value": 2, "detail": ""}]}}
    every = figures.checks_caught_at(cfg, counts)
    logged = figures.checks_caught_at(cfg, counts, logged_only=True)
    assert logged and len(logged) < len(every)
    typed = [i["text"] for i in cfg.section("paper")["checks_caught"] if not i.get("from")]
    assert not {t for t, _ in logged} & set(typed)                           # no hand-typed item on the figure
