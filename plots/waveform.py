"""Figure 7. Show every sample of the specified C3 trial without smoothing."""

import matplotlib as mpl
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D
from matplotlib.ticker import MaxNLocator
import numpy as np

from style import FONT, finish

ink, blue, orange, teal = "#212331", "#193D62", "#D35A31", "#18766E"
windows = [(0.6, 1.0, "#DDEFFB", "#4680A5"), (1.8, 2.2, "#D6F2EB", "#268678")]
STYLE = {
    "font.family": FONT,
    "font.size": 9.5,
    "text.color": ink,
    "axes.labelcolor": ink,
    "axes.edgecolor": ink,
    "axes.linewidth": 0.72,
    "xtick.color": ink,
    "ytick.color": ink,
    "xtick.major.width": 0.65,
    "ytick.major.width": 0.65,
    "xtick.major.size": 2.8,
    "ytick.major.size": 2.8,
    "xtick.major.pad": 2.4,
    "ytick.major.pad": 2.4,
    "axes.spines.top": False,
    "axes.spines.right": False,
    "xtick.labelsize": 9.2,
    "ytick.labelsize": 9.2,
    "axes.labelsize": 9.6,
    "pdf.fonttype": 42,
    "ps.fonttype": 42,
    "svg.fonttype": "none",
    "path.simplify": False,
    "svg.hashsalt": "sparc-eeg-7",
    "mathtext.fontset": "stix",
    "legend.frameon": False,
}


@mpl.rc_context(STYLE)
def waveform(source):
    csv = np.genfromtxt(source, names=True, delimiter=",", encoding="utf-8-sig")
    t, x, y, e = [csv[j] for j in ("time_s", "clean", "marked", "difference")]
    assert len(x) == 640 and np.allclose(t, np.arange(640) / 160) and np.allclose(y - x, e, atol=2e-7)
    assert np.allclose(e[:320], e[320:], atol=1e-5)
    f = plt.figure(figsize=(135 / 25.4, 116 / 25.4))
    a = f.add_axes([0.123, 0.709, 0.851, 0.191])
    b = f.add_axes([0.123, 0.407, 0.353, 0.181])
    c = f.add_axes([0.62, 0.407, 0.353, 0.181])
    d = f.add_axes([0.123, 0.111, 0.851, 0.153])

    def label(x0, y0, tag, title):
        f.text(x0, y0, tag, fontsize=12.5, weight="bold", va="center")
        f.text(x0 + 0.041, y0, title, fontsize=10.4, weight="bold", va="center")

    def both(ax, lo, hi, full=False):
        sel = (t >= lo) & (t <= hi)
        ax.plot(
            t[sel], x[sel], lw=1.08 if full else 1.38, color=blue, label="Original", solid_capstyle="round"
        )
        ax.plot(
            t[sel], y[sel], lw=0.89 if full else 1.12, color=orange, ls=(0, (3.1, 2.2)), label="Watermarked"
        )
        ax.set_xlim(lo, hi)
        ax.margins(y=0.10)
        ax.yaxis.set_major_locator(MaxNLocator(nbins=4, min_n_ticks=3))
        ax.set_ylabel("Amplitude (z)", labelpad=2.0)

    label(0.009, 0.963, "a", "EEG at C3")
    both(a, 0, 4, True)
    a.set_xticks(np.arange(9) * 0.5)
    f.legend(
        handles=[
            Line2D([], [], color=blue, lw=1.5, label="Original EEG"),
            Line2D([], [], color=orange, lw=1.4, ls=(0, (3.1, 2.2)), label="Watermarked EEG"),
        ],
        loc="center right",
        bbox_to_anchor=(0.987, 0.962),
        bbox_transform=f.transFigure,
        handlelength=2.05,
        handletextpad=0.5,
        borderaxespad=0,
        borderpad=0,
        columnspacing=1.2,
        ncol=2,
        fontsize=9.5,
    )
    for j, (lo, hi, tint, accent) in enumerate(windows):
        ax = (b, c)[j]
        tag = "bc"[j]
        a.axvspan(lo, hi, facecolor=tint, ec="none", zorder=-2)
        a.plot([lo, hi], [1, 1], color=accent, transform=a.get_xaxis_transform(), lw=1.45, clip_on=False)
        a.text(
            (lo + hi) / 2,
            1.035,
            tag,
            transform=a.get_xaxis_transform(),
            color=accent,
            fontsize=10.2,
            weight="bold",
            ha="center",
            va="bottom",
        )
        label([0.009, 0.506][j], 0.632, tag, f"{lo:.1f}–{hi:.1f} s")
        both(ax, lo, hi)
        ax.set_xticks(np.linspace(lo, hi, 5))
        ax.set_xticklabels([f"{z:.1f}" for z in np.linspace(lo, hi, 5)])
        ax.spines["bottom"].set_color(accent)
        ax.spines["bottom"].set_linewidth(1.35)
    label(0.009, 0.311, "d", "Watermark waveform")
    f.text(0.983, 0.311, "Watermarked EEG − original EEG", ha="right", va="center", color=teal, fontsize=9.5)
    d.axhline(0, color="#b4bfca", lw=0.6, zorder=-2)
    d.plot(t, e, color=teal, lw=0.82)
    d.set_xlim(0, 4)
    d.set_xticks(np.arange(9) * 0.5)
    u = np.ceil(np.max(np.abs(e)) * 100) / 100
    d.set_ylim(-1.05 * u, 1.05 * u)
    d.set_yticks([-0.2, 0, 0.2])
    d.set_ylabel("Amplitude (z)", labelpad=1.3)
    d.set_xlabel("Time (s)", labelpad=2.4)

    finish(f, "waveform", dpi=420)
