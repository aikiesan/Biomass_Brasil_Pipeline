"""House style of the paper figures: the NIPE/Unicamp cartographic style (e-methane paper, Fig 2),
at Geocarto International's sizes.

* The whole figure is laid out in MILLIMETRES on one canvas (`Canvas`): every axis is placed in mm,
  and an overlay axis in mm (0..FW, 0..FH) carries legends, scale bars, connectors and credits.
* Maps are drawn at a FIXED map scale S (metres per mm) in SIRGAS 2000 / Brazil Polyconic
  (EPSG:5880, display only), so panels of a figure share one true scale bar.
* Under each map a strip: two-tone north arrow, alternating 0–500–1000 km scale bar, credits.
* Legend as a structured block: "LEGEND" header, group titles, 2.45 mm row pitch, 4 mm handles.
* Arial-metric sans (Liberation Sans in the Docker image, so output is identical everywhere).
  Sizes at final scale: legend items 5.4 pt, group titles 5.8 pt, "LEGEND" 6.8 pt bold, credits
  4.7 pt, state labels 4.5 pt; chart text 6–7 pt.
* One colour per crop in every figure (Okabe–Ito as in the NIPE figure). The palette validator
  flags the yellow (citrus) as too light for a bare line and citrus/sugarcane as close under
  deuteranopia, so crop lines carry dark-edged markers, light colours get a dark casing, perennials
  are dashed and lines are labelled directly.
* Export: PDF + SVG + PNG 600 dpi + TIFF 600 dpi LZW, white background; final size logged in mm.
"""

from __future__ import annotations

import logging
import re
from pathlib import Path

import numpy as np

log = logging.getLogger("bbp")

MM = 1 / 25.4
FULL_W = 132.0                  # Geocarto text block (mm)
HALF_W = 90.0
MAX_H = 190.0

FONTS = ["Arial", "Liberation Sans", "Helvetica", "DejaVu Sans"]
FS_ITEM, FS_TITLE, FS_HEAD = 5.4, 5.8, 6.8      # legend items / group titles / "LEGEND"
FS_CRED, FS_STATE, FS_SCALE = 4.7, 4.5, 4.7
FS_TEXT, FS_LABEL = 6.0, 6.5                     # chart ticks / chart axis labels and panel titles
ROW, GROUP_GAP, HW, TXT = 2.45, 2.3, 4.0, 1.3   # legend row pitch, gap between groups, handle width, gap (mm)
STRIP = 12.0                                     # band under a map: north arrow, scale bar, credits (mm)

INK = "#1a1a1a"
MUTED = "#555555"
STATE_EDGE, COUNTRY_EDGE, STATE_LABEL = "#8a8a8a", "#4d4d4d", "#4a4a4a"
HAIR = "#bfbfbf"
FAINT = "#ececec"
DETAIL = "#c1121f"
DETAIL_LS = (0, (2, 1.2))
CREDIT_PROJ = "Projection: SIRGAS 2000 / Brazil Polyconic (EPSG:5880)"
CREDIT_CARTO = "Cartography: CP2b NIPE/Unicamp"

CROP_COLORS = {"soybean": "#0173b2", "corn_2nd": "#e69f00", "sugarcane": "#029e73", "coffee": "#d55e00",
               "citrus": "#ece133", "cotton": "#56b4e9", "rice": "#cc78a7", "corn_1st": "#9a9a9a"}
LIGHT = {"citrus", "cotton", "corn_2nd"}         # need a dark casing as lines on white
CROP_MARKERS = {"soybean": "o", "corn_2nd": "s", "sugarcane": "^", "coffee": "D", "citrus": "v", "cotton": "P",
                "rice": "X", "corn_1st": "."}
CROP_SHORT = {"soybean": "Soybean", "corn_2nd": "Maize (2nd season)", "sugarcane": "Sugarcane", "coffee": "Coffee",
              "citrus": "Citrus", "cotton": "Cotton", "rice": "Rice", "corn_1st": "Maize (1st season)"}
PERENNIAL = {"sugarcane", "coffee", "citrus"}
DECLARED_COLOR = MUTED

# The two area sources keep one fixed pair in every figure: MapBiomas (satellite, observed) blue, IBGE PAM
# (statistics, declared) ochre; a blue/orange pair stays apart under deuteranopia and protanopia. Diverging
# observed/declared scales run from the PAM colour (the satellite sees less) through grey (the sources agree)
# to the MapBiomas colour (the satellite sees more). Everything that is neither a crop nor a source is grey.
SOURCE_COLORS = {"mapbiomas": "#2f6690", "pam": "#b5731b"}
AGREE_GREY = "#d6d6d6"


def _mix(c: str, t: float, with_: str = "#ffffff") -> str:
    """`c` mixed with `with_` (t = 0: c, t = 1: with_), as hex."""
    from matplotlib.colors import to_hex, to_rgb

    a, b = np.array(to_rgb(c)), np.array(to_rgb(with_))
    return to_hex(a + (b - a) * t)


def source_classes() -> list[str]:
    """Five diverging classes, low to high: PAM strong, PAM light, agree, MapBiomas light, MapBiomas strong."""
    pam, mb = SOURCE_COLORS["pam"], SOURCE_COLORS["mapbiomas"]
    return [_mix(pam, 0.0, "#000000"), _mix(pam, 0.5), AGREE_GREY, _mix(mb, 0.5), mb]


def source_cmap():
    """The same diverging scale as a continuous colormap (heat tables)."""
    from matplotlib.colors import LinearSegmentedColormap

    c = source_classes()
    return LinearSegmentedColormap.from_list("source_pair", [c[0], c[1], "#f2f2f2", c[3], c[4]])


def chart_axes(a, grid: str | None = "y"):
    """Hairline chart axes: 3–5 solid FAINT gridlines, and the axis line drawn as the first gridline (the same
    weight, one step darker so it reads as the baseline), never a heavier stroke. Callers set 3–5 ticks."""
    for side in ("left", "bottom"):
        a.spines[side].set_linewidth(0.4)
        a.spines[side].set_color(HAIR)
    if grid in ("x", "y", "both"):
        a.grid(axis=grid, color=FAINT, lw=0.4, ls="-")
    a.tick_params(width=0.4, color=HAIR)
    return a


def release_tag(data_dir: Path) -> str | None:
    """The identity of the release the figures are drawn from: `bbp <version> · <commit> · <created>` from
    data/release/manifest.json, or None when no release has been published from this data folder."""
    from bbp.release import DIRTY, is_dirty, read_current_manifest

    m = read_current_manifest(data_dir)
    if m is None:
        return None
    full = m.get("git_commit") or "no-git"
    commit = full.removesuffix(DIRTY)[:12] + (DIRTY if is_dirty(full) else "")
    return f"bbp {m.get('version', '?')} · {commit} · {m.get('created', '?')}"

# Land-cover display groups (bbp.landcover): the paper crops in their crop colours, saturated; natural
# vegetation, pasture and forest plantation in the MapBiomas Collection 11 legend colours (forest formation,
# pasture, forest plantation: legend_code_mapbiomas_brazil_collection_11.csv); water and built-up stay light,
# since the MapBiomas blue and red would read as soybean and coffee. Soybean followed by a 2nd-season crop
# takes the colour of that crop (corn orange, cotton blue): the field holds two residues a year.
LANDCOVER_COLORS = {
    "soybean": CROP_COLORS["soybean"], "soy_corn2": CROP_COLORS["corn_2nd"], "soy_cotton2": CROP_COLORS["cotton"],
    "sugarcane": CROP_COLORS["sugarcane"], "coffee": CROP_COLORS["coffee"], "citrus": CROP_COLORS["citrus"],
    "cotton": CROP_COLORS["cotton"], "rice": CROP_COLORS["rice"],
    "other_crops": "#c2b394", "pasture": "#edde8e", "plantation": "#7a5900", "natural": "#7dc975",
    "water": "#c8dae6", "built": "#bdbdbd",
}
LANDCOVER_LEGEND = [            # (display groups drawn with one swatch, label); soybean + cotton shares cotton's
    (("soybean",), "Soybean"),
    (("soy_corn2",), "Soybean + maize (2nd season)"),
    (("sugarcane",), "Sugarcane"),
    (("coffee",), "Coffee"),
    (("citrus",), "Citrus"),
    (("cotton", "soy_cotton2"), "Cotton (incl. 2nd season)"),
    (("rice",), "Rice"),
    (("other_crops",), "Other crops"),
    (("pasture",), "Pasture and mosaic of uses"),
    (("plantation",), "Forest plantation"),
    (("natural",), "Natural vegetation"),
    (("water",), "Water"),
    (("built",), "Urban and other built-up"),
]


def setup() -> str:
    """Apply the rcParams; returns the font family actually used."""
    import matplotlib as mpl
    from matplotlib import font_manager

    mpl.use("Agg")
    names = {f.name for f in font_manager.fontManager.ttflist}
    family = next((f for f in FONTS if f in names), "DejaVu Sans")
    if family not in ("Arial", "Liberation Sans", "Helvetica"):
        log.warning("no Arial-metric font installed; using %r (rebuild the Docker image)", family)
    mpl.rcParams.update({
        "font.family": "sans-serif", "font.sans-serif": FONTS, "font.size": FS_TEXT,
        "mathtext.fontset": "custom", "mathtext.rm": family, "mathtext.it": f"{family}:italic",
        "mathtext.bf": f"{family}:bold",
        "axes.titlesize": FS_LABEL, "axes.titleweight": "bold", "axes.titlelocation": "left", "axes.titlepad": 3,
        "axes.labelsize": FS_LABEL, "axes.labelcolor": INK, "axes.edgecolor": MUTED, "axes.linewidth": 0.5,
        "axes.spines.top": False, "axes.spines.right": False, "axes.grid": False, "axes.axisbelow": True,
        "axes.facecolor": "none",
        "grid.color": FAINT, "grid.linewidth": 0.4,
        "xtick.labelsize": FS_TEXT, "ytick.labelsize": FS_TEXT, "xtick.color": MUTED, "ytick.color": MUTED,
        "xtick.labelcolor": INK, "ytick.labelcolor": INK, "xtick.major.width": 0.5, "ytick.major.width": 0.5,
        "xtick.major.size": 2.2, "ytick.major.size": 2.2, "xtick.major.pad": 1.6, "ytick.major.pad": 1.6,
        "legend.frameon": False, "legend.fontsize": FS_ITEM,
        "lines.linewidth": 0.9, "lines.markersize": 3.0, "patch.linewidth": 0.4, "hatch.linewidth": 0.35,
        "text.color": INK, "pdf.fonttype": 42, "ps.fonttype": 42, "svg.fonttype": "none",
        "figure.facecolor": "white", "savefig.facecolor": "white", "figure.dpi": 150,
    })
    return family


# ---------------------------------------------------------------------------
# crops
# ---------------------------------------------------------------------------
def crop_style(crop: str) -> dict:
    return {"color": CROP_COLORS.get(crop, MUTED), "marker": CROP_MARKERS.get(crop, "o"),
            "linestyle": (0, (3.5, 1.4)) if crop in PERENNIAL else "-"}


def crop_line(ax, x, y, crop: str, lw: float = 0.9, ms: float = 3.0, marker: bool = True, **kw):
    """A crop's line: its colour, dashed if perennial, dark-edged marker, dark casing if the colour is light."""
    import matplotlib.patheffects as pe

    st = crop_style(crop)
    effects = [pe.Stroke(linewidth=lw + 0.7, foreground=MUTED), pe.Normal()] if crop in LIGHT else None
    (line,) = ax.plot(x, y, color=st["color"], ls=st["linestyle"], lw=lw, marker=st["marker"] if marker else None,
                      ms=ms, mec=INK, mew=0.3, path_effects=effects, **kw)
    return line


def label(crop: str) -> str:
    return CROP_SHORT.get(crop, crop)


def direct_labels(ax, ends: list[tuple[str, float, float, str]], x_pad: float = 0.0, min_gap: float = None,
                  fontsize: float = FS_TEXT):
    """Labels at line ends, spread symmetrically around their lines; leader lines where moved."""
    if not ends:
        return
    y0, y1 = ax.get_ylim()
    gap = min_gap if min_gap is not None else (y1 - y0) * 0.055
    order = sorted((e for e in ends if np.isfinite(e[2])), key=lambda e: e[2])
    pos = [e[2] for e in order]
    for _ in range(200):
        moved = False
        for i in range(1, len(pos)):
            d = pos[i] - pos[i - 1]
            if d < gap - 1e-12:
                pos[i - 1] -= (gap - d) / 2
                pos[i] += (gap - d) / 2
                moved = True
        lo = y0 + gap * 0.3
        if pos and pos[0] < lo:
            pos = [p + lo - pos[0] for p in pos]
        if not moved:
            break
    for (text, x, y, _color), yy in zip(order, pos, strict=True):
        ax.annotate(text, (x, y), xytext=(x + x_pad, yy), textcoords="data", va="center", ha="left",
                    fontsize=fontsize, color=INK, annotation_clip=False,
                    arrowprops=None if abs(yy - y) < gap * 0.25 else
                    {"arrowstyle": "-", "lw": 0.4, "color": MUTED, "shrinkA": 0, "shrinkB": 0})


# ---------------------------------------------------------------------------
# the millimetre canvas
# ---------------------------------------------------------------------------
def canvas(fw: float, fh: float, host=None):
    """A Canvas of fw × fh mm, or, with `host` (a callable (fw, fh) -> Canvas), whatever the host gives: a figure
    function written with `cv = canvas(FW, FH, host)` can be drawn alone or inside a composite figure."""
    return host(fw, fh) if host is not None else Canvas(fw, fh)


HEAD_H = 4.5          # mm: panel title above a stacked part


class Stack:
    """Composite figures from figure functions drawn one under the other, still vector.

        st = Stack(gap=4.0)
        st.add("a", lambda host: x04(ctx, host=host))
        st.add("b", lambda host: x01(ctx, host=host))
        cv = st.draw()        # one Canvas: each part drawn at its own size, in order from the top

    Each part is drawn twice: once alone to measure it (then discarded), once in its place."""

    def __init__(self, gap: float = 3.0, ck=None):
        self.gap, self.ck = gap, ck           # ck: checks the measuring pass adds are dropped (drawn twice)
        self.parts: list[tuple[str, object]] = []

    def add(self, prefix: str, draw, head: str | None = None):
        """`head`: a panel title drawn above the part (for parts that have no letter of their own)."""
        self.parts.append((prefix, draw, head))

    def draw(self):
        import matplotlib.pyplot as plt

        sizes = []
        for _, draw, _ in self.parts:
            n = len(self.ck.checks) if self.ck is not None else 0
            cv = draw(None)
            if self.ck is not None:
                del self.ck.checks[n:]
            if cv is None:
                sizes.append(None)
                continue
            sizes.append((cv.fw, cv.fh))
            plt.close(cv.fig)
        kept = [(p, d, hd, s) for (p, d, hd), s in zip(self.parts, sizes, strict=True) if s is not None]
        if not kept:
            return None
        fw = max(s[0] for *_, s in kept)
        fh = sum(s[1] + (HEAD_H if hd else 0.0) for _, _, hd, s in kept) + self.gap * (len(kept) - 1)
        root = Canvas(fw, fh)
        y = fh
        for prefix, draw, hd, (_, h) in kept:
            if hd:
                root.text(1.0, y - 0.4, hd, fontsize=FS_LABEL, fontweight="bold", va="top")
                y -= HEAD_H
            y -= h
            draw(lambda fw_, fh_, _y=y, _p=prefix: SubCanvas(root, 0.0, _y, fw_, fh_, prefix=f"{_p}_"))
            y -= self.gap
        return root


class Canvas:
    """A figure of FW × FH mm; `ax()` places axes in mm, `ov` is an overlay axis in mm."""

    def __init__(self, fw: float, fh: float):
        import matplotlib.pyplot as plt

        self.fw, self.fh = float(fw), float(fh)
        self.fig = plt.figure(figsize=(fw * MM, fh * MM))
        self.panels: dict[str, tuple[float, float, float, float]] = {}
        self._hide: dict[str, list] = {}
        self._connectors: list = []
        self.ov = self.ax(0, 0, fw, fh, z=10)
        self.ov.set_xlim(0, fw)
        self.ov.set_ylim(0, fh)
        self.ov.axis("off")

    def ax(self, x: float, y: float, w: float, h: float, z: float = 1, transparent: bool = True):
        a = self.fig.add_axes((x / self.fw, y / self.fh, w / self.fw, h / self.fh), zorder=z)
        if transparent:
            a.patch.set_alpha(0)
        return a

    def map_ax(self, x: float, y: float, extent: tuple[float, float, float, float], scale: float, z: float = 1):
        """Map axes at (x, y) mm showing `extent` (x0, x1, y0, y1, metres) at `scale` metres per mm."""
        x0, x1, y0, y1 = extent
        a = self.ax(x, y, (x1 - x0) / scale, (y1 - y0) / scale, z=z)
        map_frame(a, extent)
        return a

    def text(self, x, y, s, **kw):
        kw.setdefault("fontsize", FS_ITEM)
        kw.setdefault("color", INK)
        return self.ov.text(x, y, s, **kw)

    # ---- map furniture (all in mm on the overlay) ------------------------------
    def legend(self, x: float, y_top: float, groups: list, header: str | None = "LEGEND") -> float:
        """Structured legend. groups: [(title, [(kind, spec, label), ...]), ...];
        kind: line (color, lw[, ls]) | lineon (ground, color, lw) | dot (size, fc, ec, lw)
        | patch ({"fc", "hatch", "ec"} or a colour) | marker (crop name).
        Returns the y of the last row (mm)."""
        from matplotlib.patches import Rectangle

        ov = self.ov
        y = y_top
        if header:
            ov.text(x, y, header, fontsize=FS_HEAD, fontweight="bold", va="top", ha="left", color=INK)
            y -= 3.9
        for gi, (title, rows) in enumerate(groups):
            if gi:
                y -= GROUP_GAP
            if title:
                ov.text(x, y, title, fontsize=FS_TITLE, va="center", ha="left", color=INK)
                y -= ROW
            for kind, spec, text in rows:
                hx = x + 0.6 + HW / 2
                if kind == "line":
                    ls = spec[2] if len(spec) > 2 else "-"
                    ov.plot([x + 0.6, x + 0.6 + HW], [y, y], color=spec[0], lw=spec[1], ls=ls, solid_capstyle="butt")
                elif kind == "lineon":                         # a line on a ground colour (map hairlines)
                    bg, lc_, lw_ = spec
                    ov.add_patch(Rectangle((x + 0.6, y - 0.85), HW, 1.7, fc=bg, ec="#7a7a7a", lw=0.4))
                    ov.plot([x + 0.6, x + 0.6 + HW], [y, y], color=lc_, lw=lw_, solid_capstyle="butt")
                elif kind == "dot":
                    s_, fc, ec, lw = spec
                    ov.scatter([hx], [y], s=s_, c=fc, edgecolors=ec, linewidths=lw, zorder=3)
                elif kind == "patch":
                    d = spec if isinstance(spec, dict) else {"fc": spec}
                    ov.add_patch(Rectangle((x + 0.6, y - 0.85), HW, 1.7, fc=d["fc"], ec=d.get("ec", "#7a7a7a"),
                                           lw=0.4, hatch=d.get("hatch")))
                elif kind == "marker":
                    crop_line(ov, [x + 0.6, x + 0.6 + HW], [y, y], spec, marker=False)
                    st = crop_style(spec)
                    ov.plot([hx], [y], st["marker"], color=st["color"], ms=3.0, mec=INK, mew=0.3)
                ov.text(x + 0.6 + HW + TXT, y, text, fontsize=FS_ITEM, va="center", ha="left", color=INK)
                y -= ROW
        return y + ROW

    def north(self, x: float, y: float, h: float = 4.0):
        import matplotlib.pyplot as plt

        ov = self.ov
        ov.add_patch(plt.Polygon([[x, y + h], [x - 0.32 * h, y - 0.45 * h], [x, y - 0.15 * h]], fc=INK, ec=INK,
                                 lw=0.3))
        ov.add_patch(plt.Polygon([[x, y + h], [x + 0.32 * h, y - 0.45 * h], [x, y - 0.15 * h]], fc="white", ec=INK,
                                 lw=0.3))
        ov.text(x, y + h + 0.3, "N", ha="center", va="bottom", fontsize=FS_TITLE, fontweight="bold")

    def scale(self, x: float, y: float, scale: float, seg_km: float = 500, n: int = 2, bh: float = 0.9,
              z: float = 2.0, compact: bool = False):
        """Alternating bar: n segments of seg_km at `scale` metres per mm."""
        from matplotlib.patches import Rectangle

        seg = seg_km * 1000 / scale
        for i in range(n):
            self.ov.add_patch(Rectangle((x + i * seg, y), seg, bh, fc=INK if i % 2 == 0 else "white", ec=INK, lw=0.35,
                                        zorder=z))
        if compact:                                   # one label after the bar: short bars on small insets
            self.ov.text(x + n * seg + 0.8, y + bh / 2, f"{seg_km * n:g} km", ha="left", va="center",
                         fontsize=FS_SCALE, color=INK, zorder=z + 0.1)
            return n * seg
        for i in range(n + 1):
            v = seg_km * i
            self.ov.text(x + i * seg, y - 0.6, f"{v:g}" + (" km" if i == n else ""), ha="center", va="top",
                         fontsize=FS_SCALE, color=INK, zorder=z + 0.1)
        return n * seg

    def credits(self, x: float, y_top: float, data: str, extra: str | None = None, narrow: bool = False):
        proj = CREDIT_PROJ.replace(" / Brazil", " /\nBrazil") if narrow else CREDIT_PROJ
        lines = [proj, f"Data: {data}"] + ([extra] if extra else []) + [CREDIT_CARTO]
        self.ov.text(x, y_top, "\n".join(lines), fontsize=FS_CRED, color=MUTED, va="top", ha="left",
                     linespacing=1.35)

    def strip(self, left: float, scale: float, data: str, y0: float = 0.0, seg_km: float = 500):
        """The NIPE strip under a map (12 mm): north arrow, scale bar, credits."""
        self.north(left + 3.0, y0 + 3.4)
        w = self.scale(left + 6.5, y0 + 3.2, scale, seg_km)
        self.credits(left + 6.5 + w + 6.0, y0 + 7.1, data)

    def connect(self, p0: tuple[float, float], p1: tuple[float, float]):
        (ln,) = self.ov.plot([p0[0], p1[0]], [p0[1], p1[1]], color=DETAIL, lw=0.4, ls=DETAIL_LS, zorder=2)
        self._connectors.append(ln)

    # ---- elements exported one by one, for manual layout --------------------------
    def panel(self, name: str, x0: float, y0: float, x1: float, y1: float, pad: float = 0.6, hide=()):
        """Register an element of the figure (mm box); `save(..., panels_dir=)` also writes it on its own,
        with the artists in `hide` (e.g. an inset drawn over it) left out."""
        self.panels[name] = (max(0.0, x0 - pad), max(0.0, y0 - pad), min(self.fw, x1 + pad), min(self.fh, y1 + pad))
        self._hide[name] = list(hide)

    def snapshot(self) -> tuple:
        """Mark the artists drawn so far; `since(mark)` lists those drawn after it (to hide them in a panel)."""
        ov = self.ov
        return (len(self.fig.axes), len(ov.texts), len(ov.patches), len(ov.lines), len(ov.collections))

    def since(self, mark: tuple) -> list:
        ov = self.ov
        return (list(self.fig.axes[mark[0]:]) + list(ov.texts[mark[1]:]) + list(ov.patches[mark[2]:])
                + list(ov.lines[mark[3]:]) + list(ov.collections[mark[4]:]))

    def save_panels(self, folder: Path, formats=("pdf", "svg", "png"), dpi: int = 600) -> list[Path]:
        """Each registered element cropped from the figure (connectors hidden), at final size; a
        `<folder>/layout.json` keeps where each sat (mm), to rebuild or rearrange the figure by hand."""
        import json

        from matplotlib.transforms import Bbox

        if not self.panels:
            return []
        folder.mkdir(parents=True, exist_ok=True)
        for ln in self._connectors:
            ln.set_visible(False)
        paths = []
        try:
            for key, (x0, y0, x1, y1) in self.panels.items():
                bb = Bbox.from_extents(x0 * MM, y0 * MM, x1 * MM, y1 * MM)
                hidden = [h for h in self._hide.get(key, []) if h.get_visible()]
                for h in hidden:
                    h.set_visible(False)
                for fmt in formats:
                    p = folder / f"{key}.{fmt}"
                    kw = {"facecolor": "white", "bbox_inches": bb, "pad_inches": 0}
                    if fmt in ("png", "tif", "pdf"):
                        kw["dpi"] = dpi
                    self.fig.savefig(p, **kw)
                    paths.append(p)
                for h in hidden:
                    h.set_visible(True)
        finally:
            for ln in self._connectors:
                ln.set_visible(True)
        layout = {"figure_mm": [self.fw, self.fh],
                  "panels_mm": {k: {"x": round(b[0], 2), "y": round(b[1], 2), "w": round(b[2] - b[0], 2),
                                    "h": round(b[3] - b[1], 2)} for k, b in self.panels.items()}}
        (folder / "layout.json").write_text(json.dumps(layout, indent=1), encoding="utf-8")
        log.info("  %d elements in %s", len(self.panels), folder)
        return paths

    def save(self, folder: Path, name: str, formats=("pdf", "svg", "png", "tif"), dpi: int = 600,
             panels_dir: Path | None = None, panel_formats=("pdf", "svg", "png"), release: str | None = None,
             title: str | None = None, review_dir: Path | None = None) -> list[Path]:
        """`release` (release_tag) and `title` go into the file metadata: PDF Subject/Keywords, SVG dc:description,
        PNG text chunks. TIFF carries none (Matplotlib writes no TIFF metadata).

        `review_dir`: the same figure is also written there for double-anonymous review, without the cartography
        credit or project name (`anonymous_text`), and with neither the release nor the software in the metadata. Only the
        files of `folder` are returned."""
        import matplotlib.pyplot as plt

        folder.mkdir(parents=True, exist_ok=True)
        if panels_dir is not None:
            self.save_panels(panels_dir, [f for f in panel_formats if f in formats] or ["png"], dpi)
        rel = release or "no release: drawn from data/processed without data/release/manifest.json"
        meta = {
            "pdf": {"Title": title or name, "Subject": f"Release: {rel}", "Keywords": f"bbp-release={rel}",
                    "Creator": "Biomass Brasil Pipeline (bbp figures)"},
            "svg": {"Title": title or name, "Description": f"Release: {rel}"},
            "png": {"Title": title or name, "Description": f"Release: {rel}", "Software": "bbp figures"},
        }
        paths = self._write(folder, name, formats, dpi, meta)
        if review_dir is not None:
            from matplotlib.text import Text

            for t in self.fig.findobj(Text):
                t.set_text(anonymous_text(t.get_text()))
            review_dir.mkdir(parents=True, exist_ok=True)
            plain = {fmt: {"Title": title or name} for fmt in meta}
            plain["png"]["Software"] = None
            self._write(review_dir, name, formats, dpi, plain)
        plt.close(self.fig)
        log.info("  %s: %.1f x %.1f mm", name, self.fw, self.fh)
        return paths

    def _write(self, folder: Path, name: str, formats, dpi: int, meta: dict) -> list[Path]:
        paths = []
        for fmt in formats:
            p = folder / f"{name}.{fmt}"
            kw = {"facecolor": "white"}
            if fmt in meta:
                kw["metadata"] = meta[fmt]
            if fmt in ("png", "tif", "tiff"):
                kw["dpi"] = dpi
            if fmt in ("tif", "tiff"):
                kw["pil_kwargs"] = {"compression": "tiff_lzw"}
            if fmt == "pdf":
                kw["dpi"] = dpi                      # resolution of rasterised layers (choropleths, chips)
            self.fig.savefig(p, **kw)
            paths.append(p)
        return paths


# Double-anonymous review: what a label may not say. The credit goes with the separator before it; the factor set
# is named after the project, so a label calls it by what it is.
_ANONYMOUS = ((re.compile(r"[ \n]*" + re.escape(CREDIT_CARTO)), ""),
              (re.compile(r"[ \n]*CP2b NIPE/Unicamp"), ""),
              (re.compile(r"Método CP2b (?=v\d)"), "factor set "),
              (re.compile(r"\bCP2b factors"), "Conversion factors"),
              (re.compile(r"\bCP2b (?=ref)"), ""))


def anonymous_text(text: str) -> str:
    """A label without the authors' project or institution."""
    for pattern, new in _ANONYMOUS:
        text = pattern.sub(new, text)
    return text


def map_frame(a, extent: tuple[float, float, float, float]):
    """No axis frame on maps (NIPE): limits, no ticks, no spines, no GeoPandas labels."""
    a.set_xlim(extent[0], extent[1])
    a.set_ylim(extent[2], extent[3])
    a.set_aspect("auto")                   # the axes already have the extent's aspect at scale S
    a.set_xticks([])
    a.set_yticks([])
    a.set_xlabel("")
    a.set_ylabel("")
    for s in a.spines.values():
        s.set_visible(False)


def detail_border(a):
    for s in a.spines.values():
        s.set_visible(True)
        s.set_edgecolor(DETAIL)
        s.set_linestyle(DETAIL_LS)
        s.set_linewidth(0.6)


# ---------------------------------------------------------------------------
# legibility checks: greyscale and deuteranopia renderings of the PNG
# ---------------------------------------------------------------------------
# Machado, Oliveira & Fernandes (2009), deuteranomaly severity 1.0, linear RGB
_DEUTAN = np.array([[0.367322, 0.860646, -0.227968],
                    [0.280085, 0.672501, 0.047413],
                    [-0.011820, 0.042940, 0.968881]])


_PROTAN = np.array([[0.152286, 1.052583, -0.204868],      # Machado et al. (2009), protanomaly severity 1.0
                    [0.114503, 0.786281, 0.099216],
                    [-0.003882, -0.048116, 1.051998]])
CVD = {"normal": np.eye(3), "deuteranopia": _DEUTAN, "protanopia": _PROTAN}


def _lab(rgb_linear: np.ndarray) -> np.ndarray:
    """CIE L*a*b* (D65) of linear sRGB triples (n × 3)."""
    m = np.array([[0.4124, 0.3576, 0.1805], [0.2126, 0.7152, 0.0722], [0.0193, 0.1192, 0.9505]])
    xyz = np.clip(rgb_linear, 0, 1) @ m.T / np.array([0.95047, 1.0, 1.08883])
    f = np.where(xyz > 0.008856, np.cbrt(xyz), 7.787 * xyz + 16 / 116)
    return np.stack([116 * f[:, 1] - 16, 500 * (f[:, 0] - f[:, 1]), 200 * (f[:, 1] - f[:, 2])], axis=1)


def palette_distances(colors: dict[str, str]) -> dict[str, tuple[float, str, str]]:
    """Smallest CIE76 ΔE between any two of `colors` in normal vision and simulated deuteranopia and protanopia:
    {vision: (ΔE, name, name)}. Below about 10 two colours read as one; then something other than colour must
    tell them apart (dashes, markers, direct labels)."""
    from matplotlib.colors import to_rgb

    names = list(colors)
    lin = _to_linear(np.array([to_rgb(colors[n]) for n in names]) * 255.0)
    out = {}
    for vision, mat in CVD.items():
        lab = _lab(lin @ mat.T)
        best = (np.inf, "", "")
        for i in range(len(names)):
            for j in range(i + 1, len(names)):
                d = float(np.linalg.norm(lab[i] - lab[j]))
                if d < best[0]:
                    best = (d, names[i], names[j])
        out[vision] = best
    return out


def _to_linear(c):
    c = c / 255.0
    return np.where(c <= 0.04045, c / 12.92, ((c + 0.055) / 1.055) ** 2.4)


def _to_srgb(c):
    c = np.clip(c, 0, 1)
    return np.round(255 * np.where(c <= 0.0031308, c * 12.92, 1.055 * c ** (1 / 2.4) - 0.055)).astype(np.uint8)


def simulate(png: Path, out_dir: Path, max_px: int = 1600) -> list[Path]:
    """Greyscale and deuteranopia versions of a figure PNG, for a visual check."""
    from PIL import Image

    out_dir.mkdir(parents=True, exist_ok=True)
    im = Image.open(png).convert("RGB")
    im.thumbnail((max_px, max_px))
    grey = out_dir / f"{png.stem}_grey.png"
    im.convert("L").save(grey)
    deut = _to_srgb(_to_linear(np.asarray(im, dtype=float)) @ _DEUTAN.T)
    dpath = out_dir / f"{png.stem}_deutan.png"
    Image.fromarray(deut).save(dpath)
    return [grey, dpath]


class SubCanvas(Canvas):
    """A region of another Canvas (x, y, fw × fh mm) with the Canvas API in local millimetres: axes are placed
    with the offset, the overlay is an axis of its own over the region, panels are registered on the root with
    `prefix`. Saving goes through the root."""

    def __init__(self, parent: Canvas, x: float, y: float, fw: float, fh: float, prefix: str = ""):
        self.root = getattr(parent, "root", parent)
        ox, oy = getattr(parent, "ox", 0.0), getattr(parent, "oy", 0.0)
        self.ox, self.oy = ox + x, oy + y
        self.fw, self.fh = float(fw), float(fh)
        self.fig = self.root.fig
        self.prefix = prefix
        self.panels, self._hide, self._connectors = self.root.panels, self.root._hide, self.root._connectors
        self.ov = self.root.ax(self.ox, self.oy, self.fw, self.fh, z=10)
        self.ov.set_xlim(0, self.fw)
        self.ov.set_ylim(0, self.fh)
        self.ov.axis("off")

    def ax(self, x: float, y: float, w: float, h: float, z: float = 1, transparent: bool = True):
        return self.root.ax(x + self.ox, y + self.oy, w, h, z=z, transparent=transparent)

    def panel(self, name: str, x0: float, y0: float, x1: float, y1: float, pad: float = 0.6, hide=()):
        self.root.panel(self.prefix + name, x0 + self.ox, y0 + self.oy, x1 + self.ox, y1 + self.oy, pad, hide)

    def save(self, *a, **kw):
        raise RuntimeError("save the root Canvas, not a SubCanvas")
