"""Layout and output helpers shared by the quantitative figures. Dimensions are in mm."""

from pathlib import Path

import matplotlib as mpl

mpl.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.colors import to_rgb
from matplotlib.font_manager import fontManager
from matplotlib.patches import Rectangle, FancyArrowPatch
from matplotlib.text import Text
import numpy as np

ROOT = Path(__file__).resolve().parents[1]
DATA = ROOT / "research_data" / "figures"
FIGURES = ROOT / "outputs" / "figures"
WIDTH_MM = 135.0
INK = "#22202B"
GREY = "#524F5F"
EDGE = "#968F9D"
GRID = "#D7D7DD"
PAPER = "#FFFFFF"
GOLD, LILAC, BLUE, PINK, MINT = "#FFE4A1", "#C5BBDD", "#A8CFED", "#EDBAC6", "#8BD0C5"
TINT = [LILAC, BLUE, PINK, MINT]
DARK = ["#6A568F", "#47759F", "#A84861", "#196861"]

available = {f.name for f in fontManager.ttflist}
FONT = next(name for name in ("Times New Roman", "Liberation Serif", "DejaVu Serif") if name in available)
STYLE = {
    "font.family": FONT,
    "font.size": 9.2,
    "text.color": INK,
    "axes.labelcolor": INK,
    "axes.labelsize": 9.5,
    "axes.edgecolor": INK,
    "axes.linewidth": 0.65,
    "axes.spines.top": False,
    "axes.spines.right": False,
    "axes.grid": False,
    "axes.axisbelow": True,
    "xtick.color": INK,
    "ytick.color": INK,
    "xtick.labelsize": 9.0,
    "ytick.labelsize": 9.0,
    "xtick.major.size": 2.35,
    "ytick.major.size": 2.35,
    "xtick.major.pad": 2.3,
    "ytick.major.pad": 2.0,
    "xtick.major.width": 0.65,
    "ytick.major.width": 0.65,
    "axes.labelpad": 2.8,
    "legend.frameon": False,
    "legend.fontsize": 9.2,
    "lines.solid_capstyle": "round",
    "lines.dash_capstyle": "round",
    "svg.fonttype": "none",
    "pdf.fonttype": 42,
    "ps.fonttype": 42,
    "svg.hashsalt": "sparc-eeg-2026",
    "savefig.facecolor": PAPER,
    "figure.facecolor": PAPER,
    "figure.dpi": 175,
}


def blend(c, weight):
    return (1.0 - weight) + weight * np.array(to_rgb(c))


def canvas(h):
    fig = plt.figure(figsize=(WIDTH_MM / 25.4, h / 25.4))
    fig.mm_h = h
    fig.paper = fig.add_axes([0, 0, 1, 1], xlim=(0, WIDTH_MM), ylim=(h, 0), frameon=False)
    fig.paper.set_axis_off()
    return fig


def axes(fig, x, y, w, h):
    return fig.add_axes([x / WIDTH_MM, 1 - (y + h) / fig.mm_h, w / WIDTH_MM, h / fig.mm_h])


def label(fig, x, y, txt, size=9.2, color=INK, bold=False, ha="center", italic=False, **kw):
    return fig.paper.text(
        x,
        y,
        txt,
        ha=ha,
        va="center",
        fontsize=size,
        color=color,
        weight="bold" if bold else "normal",
        style="italic" if italic else "normal",
        **kw,
    )


def heading(fig, x, y, letter, title):
    label(fig, x, y - 0.15, letter, 12.0, INK, True, "left")
    label(fig, x + 5.0, y, title, 10.4, INK, True, "left")


def rect(fig, x, y, w, h, fc, ec="none", lw=0.45, z=1, **kwargs):
    fig.paper.add_patch(Rectangle((x, y), w, h, edgecolor=ec, facecolor=fc, lw=lw, zorder=z, **kwargs))


def rule(fig, x1, y1, x2, y2, c=INK, lw=0.55, ls="-", z=2):
    fig.paper.plot([x1, x2], [y1, y2], color=c, lw=lw, ls=ls, zorder=z)


def arrow(fig, x, y, xx, yy, c=INK):
    fig.paper.add_patch(
        FancyArrowPatch(
            (x, y), (xx, yy), arrowstyle="-|>", lw=1.02, color=c, shrinkA=0, shrinkB=0, mutation_scale=9.8
        )
    )


def finish(fig, key, dpi=300):
    FIGURES.mkdir(exist_ok=True, parents=True)
    if FONT == "DejaVu Serif":
        # The bundled DejaVu glyphs are wider than the original Times lettering.
        for text in fig.findobj(Text):
            text.set_fontsize(text.get_fontsize() * 0.77)
    fig.canvas.draw()
    renderer = fig.canvas.get_renderer()
    for t in fig.findobj(Text):
        if not t.get_visible() or not t.get_text():
            continue
        box = t.get_window_extent(renderer)
        if box.width and (
            box.x0 < -0.5 or box.y0 < -0.5 or box.x1 > fig.bbox.x1 + 0.5 or box.y1 > fig.bbox.y1 + 0.5
        ):
            raise ValueError((key, t.get_text(), box.bounds, fig.bbox.bounds))
    fig.savefig(FIGURES / (key + ".pdf"), metadata={"CreationDate": None})
    fig.savefig(FIGURES / (key + ".svg"), metadata={"Date": None})
    fig.savefig(FIGURES / (key + ".png"), dpi=dpi)

    plt.close(fig)
    print(f"Saved {key}.pdf, {key}.svg and {key}.png")
