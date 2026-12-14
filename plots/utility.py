"""Figure 8. EEGNet agreement and paired participant accuracy."""

from collections import Counter
import matplotlib as mpl
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D
import numpy as np
import pandas as pd

from style import DATA, FONT, finish

INK, MUTED, GRID = "#23212D", "#524F5F", "#D9D7DF"
COHORTS = ("bci2a", "physionet")
COLOURS = ("#634A8D", "#11665F")
SHADES = ("#CCBFE5", "#91D7CE")
SYMBOLS = ("s", "o")
STR = (0.02, 0.04)
W, H = 135, 108

STYLE = {
    "font.family": FONT,
    "font.size": 9,
    "text.color": INK,
    "axes.labelsize": 9.5,
    "axes.labelcolor": INK,
    "axes.edgecolor": INK,
    "axes.spines.top": False,
    "axes.spines.right": False,
    "axes.axisbelow": True,
    "axes.linewidth": 0.65,
    "axes.labelpad": 2.6,
    "xtick.color": INK,
    "ytick.color": INK,
    "xtick.major.size": 2.2,
    "ytick.major.size": 2.2,
    "xtick.major.pad": 2.5,
    "ytick.major.pad": 2.1,
    "xtick.major.width": 0.65,
    "ytick.major.width": 0.65,
    "xtick.labelsize": 9,
    "ytick.labelsize": 9,
    "lines.solid_capstyle": "round",
    "lines.dash_capstyle": "round",
    "pdf.fonttype": 42,
    "ps.fonttype": 42,
    "svg.fonttype": "none",
    "svg.hashsalt": "sparc-eeg-utility-2026",
    "figure.dpi": 160,
    "figure.facecolor": "white",
    "savefig.facecolor": "white",
}


def read_observations():
    df = pd.read_csv(DATA / "utility.csv")
    measures = ["clean", "marked", "restored", "marked_agreement", "restored_agreement"]
    assert len(df) == 126
    assert df[measures].notna().all().all()
    assert df[measures].ge(0).all().all() and df[measures].le(1).all().all()
    keys = ["dataset", "subject", "rms"]
    assert df.groupby(keys).seed.apply(lambda s: sorted(s) == [7, 42, 2026]).all()
    assert df.groupby(["dataset", "subject"]).test_n.nunique().eq(1).all()
    assert df.groupby(["dataset", "subject", "seed"]).clean.nunique().eq(1).all()
    assert set(df.rms) == set(STR) and set(df.dataset) == set(COHORTS)
    assert list(df.drop_duplicates(["dataset", "subject"]).groupby("dataset").test_n.sum()) == [535, 286]
    # Average the three training seeds within each person, then give people equal weight.
    pts = df.groupby(keys, sort=True)[measures].mean().mul(100)
    for ds, ids in zip(COHORTS, [[8, 9], list(range(91, 110))]):
        for a in STR:
            assert pts.xs((ds, a), level=("dataset", "rms")).index.tolist() == ids
    main = pts.xs(0.04, level="rms")
    np.testing.assert_allclose(
        main.groupby(level=0).mean().values,
        [[67.20, 66.70, 67.20, 97.57, 100], [57.15, 57.34, 57.15, 99.11, 100]],
        atol=0.005,
    )
    assert np.allclose(main.restored, main.clean) and np.allclose(main.restored_agreement, 100)
    return pts


def panel(fig, x, y, w, h):
    ax = fig.add_axes([x / W, (H - y - h) / H, w / W, h / H])
    ax.grid(axis="y", lw=0.48, color=GRID, ls=(0, (2, 2)))
    return ax


def figtext(fig, x, y, txt, **kw):
    return fig.text(x / W, 1 - y / H, txt, va="center", **kw)


def header(fig, x, y, letter, label):
    figtext(fig, x, y, letter, fontsize=12, weight="bold")
    figtext(fig, x + 4.6, y, label, fontsize=10.3, weight="bold")


def dots(fig, x, y, symbol, face, edge, size=5.5):
    fig.add_artist(
        Line2D(
            [x / W],
            [1 - y / H],
            transform=fig.transFigure,
            marker=symbol,
            linestyle="none",
            ms=size,
            mew=0.9,
            mec=edge,
            mfc=face,
        )
    )


def stagger(vals, mean, xlim, ylim):
    """Separate nearby individuals horizontally without moving any measured value."""
    px = 51.5 * 72 / 25.4 / np.ptp(xlim)
    py = 30.5 * 72 / 25.4 / np.ptp(ylim)
    result = np.empty_like(vals)
    for j, ys in enumerate(vals.T):
        placed = [(0.0, mean[j] * py, 4.1)]
        for k, value in sorted(enumerate(ys), key=lambda kv: (-round(kv[1], 7), kv[0])):
            y = value * py
            for offset in [0] + [sgn * t / 5 for t in range(1, 100) for sgn in (-1, 1)]:
                if all(np.hypot(offset - x0, y - y0) >= r + 2.33 for x0, y0, r in placed):
                    placed.append((offset, y, 2.33))
                    result[k, j] = j + offset / px
                    break
            else:
                raise ValueError("No valid stacking position.")
    return result


def paired_accuracy(fig, primary):
    header(fig, 0.4, 2.6, "a", "Paired EEGNet accuracy at α = 0.04")
    dots(fig, 79.8, 2.6, "s", SHADES[0], COLOURS[0], 4.2)
    dots(fig, 83.4, 2.6, "o", SHADES[1], COLOURS[1], 4.2)
    figtext(fig, 86.2, 2.6, "Participant", fontsize=9.1)
    dots(fig, 108, 2.6, "D", INK, INK, 4.1)
    figtext(fig, 110.8, 2.6, "Group mean", fontsize=9.1)
    conditions = ["Clean", "Marked", "Subtracted"]
    for i, ds in enumerate(COHORTS):
        x0 = [13, 81.5][i]
        c, bg, marker = COLOURS[i], SHADES[i], SYMBOLS[i]
        vals = primary.loc[ds][["clean", "marked", "restored"]].to_numpy()
        mean = vals.mean(axis=0)
        dots(fig, x0 + 1.1, 9, marker, c, c, 5.2)
        figtext(fig, x0 + 4.5, 9, ["BCI2a", "PhysioNet"][i], color=c, weight="bold", fontsize=9.6)
        figtext(
            fig,
            x0 + 51.5,
            9,
            "\u2009→\u2009".join(f"{y:.2f}" for y in mean),
            ha="right",
            color=INK,
            weight="bold",
        )
        ax = panel(fig, x0, 13, 51.5, 30.5)
        ax.set_xlim(-0.32, 2.42)
        ax.set_xticks([0, 1, 2], conditions)
        ax.set_yticks([[64, 66, 68, 70], [40, 50, 60, 70, 80]][i])
        ax.set_ylim([(63.7, 70.4), (34, 81)][i])
        ax.set_ylabel("Accuracy (%)")
        pos = stagger(vals, mean, ax.get_xlim(), ax.get_ylim())
        for x, y in zip(pos, vals):
            ax.plot(x, y, color=bg, lw=1.25, alpha=0.9)
        ax.scatter(
            pos.ravel(),
            vals.ravel(),
            s=14,
            marker=marker,
            facecolor=bg,
            edgecolor=c,
            linewidths=0.65,
            zorder=3,
        )
        ax.plot(range(3), mean, color=INK, marker="D", ms=5.2, mec="white", mew=0.65, lw=1.4, zorder=2.5)


def agreement(fig, pts):
    header(fig, 0.4, 54.7, "b", "Agreement with clean predictions")
    ax = panel(fig, 13, 62, 49.8, 34)
    ax.set_ylabel("Agreement (%)")
    ax.set_xticks([0, 1], ["α = 0.02", "α = 0.04"])
    ax.set_yticks([97, 98, 99, 100])
    ax.set_xlim(-0.51, 1.51)
    ax.set_ylim(96.95, 100.45)
    for j, strength in enumerate(STR):
        for i, ds in enumerate(COHORTS):
            x = j + [-0.208, 0.208][i]
            dy = pts.xs((ds, strength), level=("dataset", "rms"))
            a, b = dy.marked_agreement.mean(), dy.restored_agreement.mean()
            c, marker = COLOURS[i], SYMBOLS[i]
            ax.plot([x, x], [a, b], color=c, lw=1.5)
            ax.plot(x, b, marker=marker, mfc="white", mec=c, mew=1.2, ms=6)
            ax.plot(x, a, marker=marker, mfc=c, mec=c, mew=1.2, ms=6)
            ax.annotate(
                f"{a:.2f}",
                (x, a),
                xytext=(0, -11.9),
                textcoords="offset points",
                color=c,
                weight="bold",
                ha="center",
                fontsize=9,
            )
    dots(fig, 13, 105.25, "o", INK, INK, 5.2)
    figtext(fig, 16.1, 105.25, "Marked")
    dots(fig, 36, 105.25, "o", "white", INK, 5.2)
    figtext(fig, 39.1, 105.25, "Subtracted")


def paired_scatter(fig, primary):
    header(fig, 68.8, 54.7, "c", "Changes by participant at α = 0.04")
    ax = panel(fig, 81.5, 62, 51.5, 34)
    ax.set_xlim(-5.2, 5.2)
    ax.set_ylim(-0.63, 5.25)
    ax.set_xticks([-4, -2, 0, 2, 4])
    ax.set_yticks(range(6))
    ax.set_xlabel("Accuracy change (pp)")
    ax.set_ylabel("Labels changed (%)")
    ax.axvline(0, ls=(0, (3, 2)), lw=0.8, color="#807887")
    for i, ds in enumerate(COHORTS):
        d = primary.loc[ds]
        pts = Counter(zip((d.marked - d.clean).round(7), (100 - d.marked_agreement).round(7)))
        if ds == "physionet":
            assert pts[0, 0] == 14 and pts[2.2222222, 2.2222222] == 2
            assert d.loc[103, "clean"] == d.loc[103, "marked"] and np.isclose(
                d.loc[103, "marked_agreement"], 95.55555556
            )
        for (x, y), n in pts.items():
            c, marker = COLOURS[i], SYMBOLS[i]
            ax.scatter(
                x,
                y,
                s=39 if n == 1 else 158 if n == 2 else 227,
                facecolor=c,
                edgecolor="white",
                marker=marker,
                linewidth=0.7,
                zorder=3,
            )
            if n > 1:
                ax.text(
                    x,
                    y,
                    str(n),
                    fontsize=9.0,
                    weight="bold",
                    ha="center",
                    va="center",
                    color="white",
                    zorder=4,
                )
    ax.annotate(
        "ID 103",
        (0, 40 / 9),
        xytext=(1.0, 4.67),
        va="center",
        ha="left",
        fontsize=9.1,
        weight="bold",
        color=COLOURS[1],
        arrowprops=dict(arrowstyle="-", color=COLOURS[1], lw=0.8, shrinkB=3.7),
        zorder=5,
    )


@mpl.rc_context(STYLE)
def utility():
    observations = read_observations()
    cohort = observations.xs(0.04, level="rms")
    fig = plt.figure(figsize=(W / 25.4, H / 25.4))
    paired_accuracy(fig, cohort)
    agreement(fig, observations)
    paired_scatter(fig, cohort)

    finish(fig, "utility")
