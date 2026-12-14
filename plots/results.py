"""Figures 4 and 6. Paired recovery, operating strength and timing sensitivity."""

import matplotlib as mpl
import numpy as np
import pandas as pd

from style import (
    BLUE,
    DARK,
    DATA,
    EDGE,
    GOLD,
    GREY,
    INK,
    LILAC,
    MINT,
    PINK,
    STYLE,
    TINT,
    arrow,
    axes,
    blend,
    canvas,
    finish,
    heading,
    label,
    rect,
    rule,
)

RECEIVERS = ["magnitude", "coherent", "magnitude_whitened", "coherent_whitened"]
LABELS = ["Uniform magnitude", "Uniform coherent", "Whitened magnitude", "Whitened coherent"]
DUR = [2, 4, 8, 16, 32]


def read_data(name, columns, expected_rows):
    frame = pd.read_csv(DATA / f"{name}.csv")
    if len(frame) != expected_rows or list(frame.columns) != columns.split():
        raise ValueError(f"Unexpected columns or number of rows in {name}.csv")
    return frame


def paired(summary):
    """Align four receiver outcomes by participant and start sample."""
    tab = pd.read_csv(DATA / "recovery_pairs.csv").sort_values(["subject", "start_sample"])
    assert tab.shape == (456, 6) and set(tab.subject) == set(range(91, 110))
    assert tab.groupby("subject").size().eq(24).all()
    assert tab.groupby("subject").start_sample.apply(lambda x: np.all(np.diff(x) > 0)).all()
    assert (tab[RECEIVERS].isin(range(33))).all().all()
    hits = (tab[RECEIVERS] == 32).groupby(tab.subject).sum()
    check = summary.query("seconds==8").pivot(index="subject", columns="receiver", values="hits")[RECEIVERS]
    np.testing.assert_array_equal(hits.values, check.values)
    return tab[RECEIVERS].to_numpy().reshape(19, 24, 4).transpose(2, 1, 0) == 32


def diagnostics(key, rows):
    """Cross-check derived numbers against the published summaries."""
    pd.testing.assert_frame_equal(
        pd.DataFrame(rows),
        pd.read_csv(DATA / f"{key}.csv"),
        check_dtype=False,
        check_exact=False,
        rtol=1e-10,
        atol=1e-10,
    )


def duration_bars(fig, pos, values, times, indices, stats):
    ax = axes(fig, *pos)
    ts = np.arange(len(times))
    ax.set_xticks(ts, times)
    ax.set_xlim(-0.52, len(times) - 0.48)
    ax.set_ylim(0, 106)
    ax.set_yticks([0, 25, 50, 75, 100])
    ax.grid(axis="y", lw=0.48, ls=(0, (2, 2)), color="#C8C8D0")
    ax.tick_params(axis="x", length=0)
    ax.set_xlabel("Excerpt duration (s)")
    ax.axvspan(
        times.index(8) - 0.49,
        times.index(8) + 0.49,
        facecolor=blend(GOLD, 0.27),
        edgecolor="#CBAA68",
        ls=(0, (3, 2)),
        lw=0.50,
        zorder=-2,
    )
    subjects = sorted(values.subject.unique())
    ix = np.random.default_rng(20261213).integers(0, len(subjects), size=(20000, len(subjects)))
    for j, i in enumerate(indices):
        df = values.loc[values.receiver == RECEIVERS[i]].copy()
        df["rate"] = 100.0 * df.hits / df.n
        rates = df.pivot(index="subject", columns="seconds", values="rate").loc[subjects, times].values
        lo, hi = np.percentile(rates[ix].mean(axis=1), [2.5, 97.5], axis=0)
        mu = rates.mean(axis=0)
        assert np.all((lo <= mu + 1e-9) & (hi >= mu - 1e-9))
        group = 0.84 / len(indices)
        x = ts + group * (j - (len(indices) - 1) / 2)
        ax.bar(x, mu, width=group * 0.91, color=TINT[i], ec=INK, lw=0.58, zorder=2)
        ax.errorbar(
            x,
            mu,
            yerr=np.maximum(0, np.array([mu - lo, hi - mu])),
            fmt="none",
            elinewidth=0.70,
            ecolor=INK,
            capsize=1.4,
            capthick=0.70,
            zorder=3,
        )
        for k, t in enumerate(times):
            stats.append(
                dict(
                    participants=len(subjects),
                    receiver=RECEIVERS[i],
                    seconds=t,
                    rate_pct=mu[k],
                    lo95_pct=lo[k],
                    hi95_pct=hi[k],
                )
            )
    return ax


@mpl.rc_context(STYLE)
def recovery():
    columns = "subject seconds receiver n hits"
    d = read_data("recovery_ac", columns, 380)
    v = read_data("recovery_b", columns, 180)
    assert set(d.subject) == set(range(91, 110)) and (d.n == 24).all()
    assert set(v.subject) == set(range(76, 91)) and (v.seconds * v.n == 96).all()
    mat = paired(d)
    assert list(mat.sum(axis=(1, 2))) == [42, 103, 427, 448]
    fig = canvas(113.3)
    heading(fig, 0.8, 3.1, "a", "Paired recovery at 8 s")
    label(fig, 134.3, 3.1, "19 participants × 24 excerpts", 9.3, GREY, False, "right")
    transitions = []
    for i in range(4):
        x = 0.9 + (i % 2) * 79.4
        y = 7.0 + (i // 2) * 32.9
        w, h = 53.8, 23.1
        rect(fig, x, y, w, h, blend(TINT[i], 0.10), INK, 0.55)
        rect(fig, x, y, w, 5.5, blend(TINT[i], 0.83), INK, 0.55)
        label(fig, x + w / 2, y + 2.8, LABELS[i], 10.0, INK, True)
        x0 = x + 1.30
        # Rows retain start time order within each participant's column.
        cw, ch = 1.76, 0.64
        for r, c in np.ndindex(24, 19):
            rect(
                fig,
                x0 + c * cw,
                y + 6.57 + r * ch,
                cw,
                ch,
                DARK[i] if mat[i, r, c] else "#DFDFE8",
                "white",
                0.135,
            )
        rect(fig, x0, y + 6.57, cw * 19, ch * 24, "none", GREY, 0.27)
        label(fig, x + 44.15, y + 11.67, f"{100*mat[i].mean():.2f}%", 11.6, DARK[i], True)
        label(fig, x + 44.15, y + 17.17, f"{mat[i].sum()}/456", 9.65, INK)
    for i, j, xx, yy, horiz in [
        (0, 1, 67.5, 18.55, 1),
        (2, 3, 67.5, 51.45, 1),
        (0, 2, 27.8, 35, 0),
        (1, 3, 107.2, 35, 0),
    ]:
        gained = (mat[j] & ~mat[i]).sum()
        lost = (mat[i] & ~mat[j]).sum()
        transitions.append(
            dict(
                source=RECEIVERS[i],
                target=RECEIVERS[j],
                gained=gained,
                lost=lost,
                unchanged=int(456 - gained - lost),
            )
        )
        if horiz:
            arrow(fig, 56.2, yy, 78.7, yy)
            label(fig, xx, yy - 3.75, "Coherence", 9.4, INK, False, "center", True)
            label(fig, xx, yy + 3.95, f"+{gained} / " + (f"−{lost}" if lost else "0"), 9.55, INK, True)
        else:
            arrow(fig, xx, 30.85, xx, 39.12)
            label(fig, xx - 2.5, yy, "Whitening", 9.4, INK, False, "right", True)
            label(fig, xx + 2.6, yy, f"+{gained} / " + (f"−{lost}" if lost else "0"), 9.55, INK, True, "left")
    # Explicit keys also give a non-colour reading of the connected matrices.
    rect(fig, 4, 65.5, 3.1, 2.5, GREY)
    label(fig, 8.5, 66.75, "All bits correct", 9.2, INK, False, "left")
    rect(fig, 36, 65.5, 3.1, 2.5, "#DFDFE8", EDGE, 0.45)
    label(fig, 40.5, 66.75, "One or more errors", 9.2, INK, False, "left")
    label(fig, 131, 66.75, "+ Gained  /  − Lost complete reads", 9.2, INK, False, "right")
    rule(fig, 0.8, 70.4, 134.1, 70.4, EDGE, 0.45)
    heading(fig, 0.8, 74.7, "b", "Primary group (19 participants)")
    heading(fig, 76.1, 74.7, "c", "Separate group (15 participants)")
    stats = []
    ax = duration_bars(fig, (13.1, 79.65, 58.95, 23.0), d, DUR, [0, 1, 2, 3], stats)
    ax.set_ylabel("Exact recovery (%)")
    duration_bars(fig, (84.4, 79.65, 49.2, 23.0), v, DUR[1:], [0, 1, 3], stats)
    diagnostics("recovery_intervals", stats)
    diagnostics("recovery_transitions", transitions)
    finish(fig, "recovery")


def timing_key(fig, x, y, i, name):
    fc = [MINT, BLUE, PINK][i]
    ec = [DARK[3], DARK[1], DARK[2]][i]
    label(fig, x + 5.6, y, name, 9.2, INK, False, "left")
    fig.paper.plot([x + 1.8], [y], marker=["o", "s", "^"][i], ls="none", ms=5.75, mfc=fc, mec=ec, mew=0.85)


@mpl.rc_context(STYLE)
def operating():
    data = read_data("operating_a", "strength seconds n new_hits", 20)
    control = read_data("operating_bc", "condition seconds n hits", 24)
    assert (data.n == 456).all() and (control.n == 456).all()
    p = data.pivot(index="strength", columns="seconds", values="new_hits").sort_index()
    q = control.pivot(index="condition", columns="seconds", values="hits")
    np.testing.assert_array_equal(p.loc[0.04, DUR[1:]], q.loc["main", DUR[1:]])
    fig = canvas(113.3)
    heading(fig, 0.8, 3.1, "a", "Exact recovery by strength and duration")
    # A common, linear 0–100% color scale for every strength. Preserve vector
    # geometry in the color key, and label each cell for monochrome reading.
    scale = mpl.colors.LinearSegmentedColormap.from_list(
        "recovery", ["#F2F5FA", "#C9E7E9", "#9CD7CF", "#5AAB9F", "#165F5C"]
    )
    label(fig, 95.2, 3.1, "0%", 9.0, GREY, False, "right")
    for i in range(128):
        # Overlap adjacent strips to avoid hairline seams in PDF readers.
        rect(fig, 96.5 + 26.8 * i / 128, 1.85, 26.8 / 128 * (1 if i == 127 else 2), 2.48, scale(i / 127))
    rect(fig, 96.5, 1.85, 26.8, 2.48, "none", EDGE, 0.36)
    label(fig, 124.7, 3.1, "100%", 9.0, GREY, False, "left")
    x0, dx = 18.4, 23.3
    label(fig, 8.9, 9.5, "Strength α", 9.25, INK, True)
    for i, t in enumerate(DUR):
        label(fig, x0 + dx * (i + 0.5) - 0.3, 9.5, f"{t} s", 9.4, INK, True)
    for j, alpha in enumerate(p.index):
        yy = 12.55 + 7.25 * j
        label(fig, 8.9, yy + 3.35, f"{alpha:.2f}", 9.5, INK, True)
        for i, t in enumerate(DUR):
            hits = int(p.loc[alpha, t])
            v = hits / 456
            x = x0 + dx * i
            rect(fig, x, yy, dx - 0.62, 6.64, scale(v))
            if hits == 448:
                rect(fig, x + 0.27, yy + 0.27, dx - 1.16, 6.1, "none", INK, 0.75)
                rect(fig, x + 0.55, yy + 0.55, dx - 1.72, 5.54, "none", GOLD, 1.05)
            label(
                fig,
                x + (dx - 0.62) * 0.5,
                yy + 3.42,
                f"{100*v:.2f}%",
                9.65,
                "#FFFFFF" if v >= 0.82 else "#121D27",
                hits == 448,
            )
    rule(fig, 0.8, 43.6, 134.1, 43.6, EDGE, 0.45)
    heading(fig, 0.8, 47.7, "b", "A 100-ms interruption")
    heading(fig, 71.6, 47.7, "c", "Clock mismatch")
    # Normalized schematic time strips. Only the identity of the three
    # segments matters. Neither gap width nor delay encodes a measured rate.
    label(fig, 46.2, 53.3, "Time axis (schematic)", 9.0, GREY, True, "center", True)
    label(fig, 113.3, 53.3, "Drift after 32 s", 9.0, GREY, True, "center", True)
    lag = []
    for i, (title, ppm) in enumerate([("No gap", 100), ("Zero-filled", 500), ("Gap closed", 1000)]):
        yy = 58.8 + 5.6 * i
        timing_key(fig, 1.0, yy, i, title)
        timing_key(fig, 71.8, yy, i, f"{ppm:,} ppm")
        x = 26.7
        # Position of the uninterrupted segment and the remaining signal.
        rect(fig, x, yy - 1.68, 16.9, 3.36, blend(LILAC, 0.90), INK, 0.42)
        if i == 0:
            rect(fig, x + 16.9, yy - 1.68, 5, 3.36, GOLD, INK, 0.42)
        gap = x + (16.9 if i == 1 else 33.8)
        if i > 0:
            rect(fig, gap, yy - 1.68, 5, 3.36, "white", GREY, 0.42, hatch="////")
        rect(fig, x + (21.9 if i != 2 else 16.9), yy - 1.68, 16.9, 3.36, BLUE, INK, 0.42)
        # At nominal time t the queried time is t/(1+epsilon).
        dt = 32000 * (ppm * 1e-6) / (1 + ppm * 1e-6)
        lag.append(dict(ppm=ppm, nominal_seconds=32, lag_ms=dt))
        rect(fig, 96.2, yy - 1.55, 23.9, 3.10, "#F4F3F6", EDGE, 0.35)
        rect(fig, 96.2, yy - 1.55, 23.9 * dt / 32, 3.10, [MINT, BLUE, PINK][i], INK, 0.38)
        label(fig, 134, yy, f"{dt:.1f} ms", 9.05, INK, False, "right")
    diagnostics("clock_lag", lag)
    # Three markers occupy separate horizontal positions for each duration.
    # Symbols at the same duration represent matched excerpts.
    sets = [["main", "zero_100ms", "close_100ms"], ["clock_100ppm", "clock_500ppm", "clock_1000ppm"]]
    for j, names in enumerate(sets):
        ax = axes(fig, 13.1 if not j else 80.9, 75.9, 53.1, 26.75)
        ax.set_xticks(range(4), DUR[1:])
        ax.set_xlabel("Excerpt duration (s)")
        ax.set(xlim=(-0.36, 3.36), ylim=(-2.5, 107), yticks=[0, 25, 50, 75, 100])
        ax.grid(axis="y", lw=0.46, ls=(0, (2.4, 2.4)), color="#CACAD0")
        ax.tick_params(axis="x", length=0)
        if j == 0:
            ax.set_ylabel("Exact recovery (%)")
        for i, name in enumerate(names):
            x = np.arange(4) + (i - 1) * 0.157
            r = 100 * q.loc[name, DUR[1:]].to_numpy() / 456
            fc = [MINT, BLUE, PINK][i]
            ec = [DARK[3], DARK[1], DARK[2]][i]
            ax.plot(
                x,
                r,
                marker=["o", "s", "^"][i],
                lw=1.40,
                ls=["-", (0, (3, 2)), "-"][i],
                c=ec,
                ms=5.65,
                mec=ec,
                mfc=fc,
                mew=0.85,
                zorder=3 + i,
                clip_on=False,
            )
        # Mark two examples used in the text; these are exact counts.
        k = 1 if j == 0 else 3
        ax.annotate(
            f"{int(q.loc[names[-1],DUR[k+1]])}/456",
            (x[k], r[k]),
            xytext=(-3 if j == 0 else -24, 20 if j == 0 else 16),
            textcoords="offset points",
            ha="right",
            va="center",
            arrowprops=dict(arrowstyle="-", color=DARK[2], lw=0.68, shrinkB=4),
            color=DARK[2],
            fontsize=9.2,
            weight="bold",
        )
    finish(fig, "operating")
