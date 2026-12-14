"""Figure 5. Matched-strength comparisons calculated from integer counts."""

import csv

import matplotlib as mpl
import numpy as np

from style import (
    BLUE,
    DATA,
    EDGE,
    GOLD,
    GREY,
    INK,
    LILAC,
    MINT,
    STYLE,
    axes,
    blend,
    canvas,
    finish,
    heading,
    label,
    rect,
    rule,
)

HEIGHT_MM = 113.3
CSV = DATA / "comparison.csv"
METHODS = {
    "dsftan": ("DS-FTAN", BLUE, "#396994", "o"),
    "rpw": ("RPW-EEG", LILAC, "#66518C", "s"),
    "sparc": ("SPARC-EEG", MINT, "#15645D", "D"),
}
SINGLE = {
    "shift_0.75s": "Circular shift",
    "resample_50": "Resampling",
    "bandpass_4_40": "Bandpass filter",
    "noise_0.08": "Gaussian noise",
    "packet_25": "Two zero masks",
    "channels_50": "Half the channels",
    "rereference": "Average reference",
}
# Dataset -> target RMS, window duration, participants, epochs/excerpts, conditions.
PROTOCOLS = {
    "bci2a": ("0.06", 4, 2, 1036, (*SINGLE, "clean", "combined")),
    "physionet": ("0.06", 4, 19, 286, (*SINGLE, "clean", "combined")),
    "R12_stream": ("0.04", 8, 19, 456, ("clean", "combined_known_ids")),
}


def read_rows(path):
    with path.open(encoding="utf-8-sig", newline="") as stream:
        return list(csv.DictReader(stream))


def observations():
    values = {}
    for row in read_rows(CSV):
        dataset, condition, method = row["dataset"], row["condition"], row["method"]
        rms, seconds, subjects, n, conditions = PROTOCOLS[dataset]
        key = dataset, condition, method
        assert key not in values and method in METHODS and condition in conditions
        assert row["receiver"] == ("coherent_whitened" if method == "sparc" else method)
        assert row["budget"] == rms and int(row["bits"]) == 32
        assert (int(row["seconds"]), int(row["subjects"]), int(row["n"])) == (seconds, subjects, n)
        hits, correct = int(row["exact_count"]), int(row["correct_bits"])
        assert 0 <= hits <= n and 32 * hits <= correct <= 31 * n + hits
        values[key] = (100 * correct / (32 * n), 100 * hits / n)
    assert len(values) == 60
    return values


def legend(fig):
    for x, (name, fill, edge, mark) in zip((16.7, 54, 91.3), METHODS.values()):
        rect(fig, x, 1.95, 7.0, 3.10, fill, edge, 0.58)
        fig.paper.plot(x + 3.5, 3.5, marker=mark, ms=5.7, mfc=fill, mec=INK, mew=0.75)
        label(fig, x + 9, 3.5, name, size=9.65, ha="left")


def individual(fig, values):
    """Use mirrored zero-based axes with shared transformation labels."""
    top, height = 14.65, 43.4
    gap = height / len(SINGLE)
    heading(fig, 0.8, 9.92, "a", "BCI2a")
    heading(fig, 83.4, 9.92, "b", "PhysioNet")
    label(fig, 51.6, 9.92, "1,036 epochs", color=GREY, ha="right")
    label(fig, 134, 9.92, "286 epochs", color=GREY, ha="right")
    for i, name in enumerate(SINGLE.values()):
        line_y = top + i * gap
        if i == 5:
            rect(fig, 0.9, line_y, 133.2, gap, blend(GOLD, 0.35), "#B58017", 0.72, ls=(0, (3, 2)))
        label(fig, 67.5, line_y + gap / 2, name, size=9.15, bold=i == 5)
    for start, dataset, mirror in [(3, "bci2a", True), (83.4, "physionet", False)]:
        ax = axes(fig, start, top, 48.6, height)
        ax.patch.set_alpha(0)
        ax.set_ylim(len(SINGLE) - 0.5, -0.5)
        ax.set_yticks([])
        ax.set_xticks([0, 25, 50, 75, 100])
        ax.set_xlim((103, 0) if mirror else (0, 103))
        ax.spines["left"].set_visible(not mirror)
        ax.spines["right"].set_visible(mirror)
        ax.grid(axis="x", ls=(0, (2, 2)), lw=0.46, color="#C8C8D0")
        ax.set_xlabel("Bit accuracy (%)")
        for j, (method, (_, fill, edge, _)) in enumerate(METHODS.items()):
            ba = [values[dataset, condition, method][0] for condition in SINGLE]
            ax.barh(
                np.arange(len(ba)) + (j - 1) * 0.291, ba, height=0.262, color=fill, edgecolor=edge, lw=0.56
            )


def exact(fig, values, stream):
    """The three horizontally separated markers retain every measured zero."""
    if stream:
        heading(fig, 88.8, 75.0, "d", "Continuous EEG, 8 s")
        groups = [("R12_stream", "clean"), ("R12_stream", "combined_known_ids")]
        start, width = 96, 38
    else:
        heading(fig, 0.8, 75.0, "c", "Fixed epochs, 4 s")
        groups = [(d, c) for d in ("bci2a", "physionet") for c in ("clean", "combined")]
        start, width = 12.65, 74.0
    count = len(groups)
    ax = axes(fig, start, 78.5, width, 22.95)
    ax.set_xlim(-0.50, count - 0.50)
    ax.set_ylim(0, 125)
    ax.set_yticks([0, 25, 50, 75, 100])
    ax.spines["left"].set_bounds(0, 100)
    ax.set_xticks(range(count), ["None", "Combined"] * (count // 2))
    ax.tick_params(axis="x", length=0, pad=4.2)
    if not stream:
        ax.set_ylabel("Exact recovery (%)", labelpad=1.7)
        ax.axvline(1.5, ymax=0.89, lw=0.5, color=EDGE, ls=(0, (2, 2)))
    ax.grid(axis="y", lw=0.46, color="#C8C8D0", ls=(0, (2, 2)))
    for i, (dataset, condition) in enumerate(groups):
        for j, (method, (_, fill, edge, marker)) in enumerate(METHODS.items()):
            er = values[dataset, condition, method][1]
            x = i + (j - 1) * 0.261
            ax.plot([x, x], [0, er], color=edge, lw=1.50, zorder=2)
            ax.plot(x, er, marker=marker, mfc=fill, mec=INK, mew=0.70, ms=5.8, clip_on=False, zorder=4)
            ax.text(
                x,
                er + 9.7,
                f"{er:.2f}" if er not in (0, 100) else str(int(er)),
                color=INK,
                ha="center",
                va="bottom",
                size=9.0,
                bbox=dict(facecolor="white", edgecolor="none", pad=0.18),
            )
    names = ["PhysioNet"] if stream else ["BCI2a", "PhysioNet"]
    for i, name in enumerate(names):
        span = 2 * width / count
        left = start + i * span
        rule(fig, left + 1.4, 107.6, left + span - 1.4, 107.6, EDGE, 0.5)
        label(fig, left + span / 2, 110.53, name, bold=True)


@mpl.rc_context({**STYLE, "svg.hashsalt": "sparc-eeg-comparison"})
def comparison():
    values = observations()
    fig = canvas(HEIGHT_MM)
    legend(fig)
    individual(fig, values)
    rule(fig, 0.8, 70.53, 134.2, 70.53, EDGE, 0.46)
    exact(fig, values, False)
    exact(fig, values, True)
    finish(fig, "comparison")
