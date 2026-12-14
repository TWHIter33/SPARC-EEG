"""Check the SPARC-EEG data release and reconstruct the main paper results.

Run with Python 3.9+ from any directory. Only the standard library is needed.
"""

import csv
import gzip
import hashlib
import json
import math
from collections import defaultdict
from functools import lru_cache
from itertools import groupby
from operator import itemgetter
from pathlib import Path
from statistics import fmean, stdev

ROOT = Path(__file__).resolve().parent
PRIMARY = tuple(range(91, 110))
INDEPENDENT = tuple(range(76, 91))
FULL = "coherent_whitened"
COMBINED = "combined_known_ids"
MAIN = ("42", "0", "0.04", "8", COMBINED)
CELL = itemgetter("seed", "draw", "strength", "seconds", "condition")
MODES = ("magnitude", "coherent", FULL, "magnitude_whitened",
         "coherent_whitened_0.001", "coherent_whitened_0.1")


def check(ok, message):
    if not ok:
        raise ValueError(message)


def equal(actual, expected, label, tolerance=1e-9):
    check(math.isclose(float(actual), float(expected), rel_tol=0, abs_tol=tolerance),
          f"{label}: got {actual}, expected {expected}")


def rows(path):
    opener = gzip.open if path.endswith(".gz") else open
    with opener(ROOT / path, "rt", encoding="utf-8", newline="") as handle:
        yield from csv.DictReader(handle)


def groups(path, *fields):
    index = defaultdict(list)
    key = itemgetter(*fields)
    for row in rows(path):
        index[key(row)].append(row)
    return index


def verify_manifest():
    files = json.loads((ROOT / "manifest.json").read_text(encoding="utf-8"))["files"]
    actual = {f.relative_to(ROOT).as_posix() for f in ROOT.glob("*/*")
              if f.is_file() and f.suffix in {".csv", ".gz", ".json"}}
    check(set(files) == actual, f"Manifest difference: {set(files) ^ actual}")
    for name, expected in files.items():
        data = (ROOT / name).read_bytes()
        equal(len(data), expected["bytes"], name)
        check(hashlib.sha256(data).hexdigest() == expected["sha256"], f"SHA-256 mismatch: {name}")
        if "rows" in expected:
            raw = gzip.decompress(data) if name.endswith(".gz") else data
            equal(len(raw.splitlines()) - 1, expected["rows"], name)
    print(f"SHA-256 verified for {len(files)} data files.")


@lru_cache(maxsize=3)
def bootstrap_weights(cohort):
    """Each row gives participant multiplicities for one complete resample."""
    ids = INDEPENDENT if cohort == "independent" else PRIMARY
    weights = []
    for row in rows(f"protocol/bootstrap_{cohort}.csv.gz"):
        counts = tuple(int(row[str(s)]) for s in ids)
        check(sum(counts) == len(ids) and min(counts) >= 0, "Invalid bootstrap weights")
        weights.append(counts)
    equal(len(weights), 20000, "Bootstrap draws")
    return weights


def interval(values, cohort):
    """Percentile interval with linear interpolation at (n - 1) times p."""
    weights = bootstrap_weights(cohort)
    equal(len(values), len(weights[0]), "Participants in interval")
    samples = sorted(sum(c * v for c, v in zip(w, values)) / len(values) for w in weights)

    def quantile(p):
        position = (len(samples) - 1) * p
        i = int(position)
        return samples[i] + (samples[i + 1] - samples[i]) * (position - i)

    return quantile(0.025), quantile(0.975)


def primary_windows():
    """Compare every window to its sampling plan, then aggregate in each condition."""
    plan = groups("protocol/primary_windows.csv", "strength", "seconds")
    expected = {}
    for cell, records in plan.items():
        starts = [(r["subject"], r["start_sample"]) for r in records]
        check(len(starts) == len(set(starts)) == 456, f"Window count at {cell}")
        check(all(int(t) % 320 for _, t in starts), f"Frame-aligned start at {cell}")
        expected[cell] = starts
    totals = {}
    paired = []
    for key, block in groupby(rows("continuous/windows.csv.gz"), CELL):
        records = list(block)
        check(key not in totals and [(r["subject"], r["start_sample"]) for r in records]
              == expected[key[2:4]], f"Invalid starts at {key}")
        if key == MAIN:
            paired = records
        counts = {}
        for mode in MODES:
            if records[0][mode]:
                bits = [int(r[mode]) for r in records]
                check(min(bits) >= 0 and max(bits) <= 32, f"Out-of-range count at {key}")
                counts[mode] = (sum(bits), bits.count(32))
        totals[key] = counts
    equal(len(totals), 200, "Primary condition count")
    for row in rows("continuous/stream.csv"):
        data = totals[CELL(row)]
        for prefix, mode in (("old", "magnitude"), ("new", row["receiver"])):
            bits, hits = data[mode]
            equal(bits, row[prefix + "_bits"], mode)
            equal(hits, row[prefix + "_hits"], mode)
            equal(hits / 456, row[prefix + "_exact"], mode)
            equal(bits / (32 * 456), row[prefix + "_ba"], mode)
    for row in rows("continuous/spatial_ablation.csv"):
        mode = row["receiver"]
        if row["loading"] in ("0.001", "0.1"):
            mode += "_" + row["loading"]
        bits, hits = totals[CELL(row)][mode]
        equal(bits, row["correct_bits"], mode)
        equal(hits, row["hits"], mode)
    for row in rows("figures/operating_a.csv"):
        _, hits = totals["42", "0", row["strength"], row["seconds"], COMBINED][FULL]
        equal(hits, row["new_hits"], "Figure 6a")
    for row in rows("continuous/electrode_indices.csv"):
        for field in ("known_ids", "reindexed"):
            condition = row["condition"] + "_" + field
            _, hits = totals["42", "0", "0.04", row["seconds"], condition][FULL]
            equal(hits, row[field + "_hits"], "Table S1")
    check([totals[MAIN][m][1] for m in ("magnitude", "coherent", "magnitude_whitened", FULL)]
          == [42, 103, 427, 448], "Table 2")
    for seconds, expected_hits in (("8", 1765), ("16", 1810), ("32", 1823)):
        hits = sum(totals["42", str(draw), "0.04", seconds, COMBINED][FULL][1]
                   for draw in range(1, 5))
        equal(hits, expected_hits, "Additional identifier and channel draws")
    return paired


def recovery():
    paired = primary_windows()
    plot = list(rows("figures/recovery_pairs.csv"))
    check([{k: r[k] for k in plot[0]} for r in paired] == plot, "Figure 4a window values")
    for row in rows("figures/recovery_transitions.csv"):
        changes = [(r[row["target"]] == "32") - (r[row["source"]] == "32") for r in paired]
        for label, delta in (("gained", 1), ("lost", -1), ("unchanged", 0)):
            equal(changes.count(delta), row[label], label)
    hits = defaultdict(int)
    reference = defaultdict(int)
    for r in paired:
        hits[int(r["subject"])] += r[FULL] == "32"
        reference[int(r["subject"])] += r["magnitude"] == "32"
    differences = [(hits[s] - reference[s]) * 100 / 24 for s in PRIMARY]
    low, high = interval(differences, "primary")
    check(min(differences) > 0 and [round(x, 2) for x in (fmean(differences), low, high)]
          == [89.04, 82.89, 94.30], "Paired recovery difference")
    plan = groups("protocol/independent_windows.csv", "subject", "seconds")
    for (person, seconds), records in plan.items():
        starts = [int(r["start_sample"]) for r in records]
        length = 160 * int(seconds)
        check(1280 < starts[0] < 1600 and starts == list(range(starts[0], starts[0] + 15360, length)),
              f"Independent windows overlap or have gaps for S{person}")
    independent = groups("continuous/nonoverlap_subjects.csv", "strength", "seconds", "receiver")
    for row in rows("continuous/nonoverlap.csv"):
        records = independent[row["strength"], row["seconds"], row["receiver"]]
        equal(sum(int(r["hits"]) for r in records), row["hits"], "Independent hits")
        for r in records:
            equal(len(plan[r["subject"], r["seconds"]]), r["n"], "Independent window count")
    validation = {int(r["subject"]): int(r["hits"]) for r in independent["0.04", "8", FULL]}
    intervals = groups("figures/recovery_intervals.csv", "participants", "receiver", "seconds")
    for label, ids, data, n, target in (
        ("primary", PRIMARY, hits, 24, 448),
        ("independent", INDEPENDENT, validation, 12, 173),
    ):
        check(set(data) == set(ids) and sum(data.values()) == target, label)
        rates = [100 * data[s] / n for s in ids]
        low, high = interval(rates, label)
        [row] = intervals[str(len(ids)), FULL, "8"]
        equal(low, row["lo95_pct"], label)
        equal(high, row["hi95_pct"], label)
        equal(fmean(rates), row["rate_pct"], label)
        print(f"8 s {label}: {target}/{n * len(ids)} = {fmean(rates):.2f}% "
              f"(95% CI {low:.2f} to {high:.2f}%).")
    baseline = sum(reference.values())
    print(f"Uniform magnitude averaging: {baseline}/456 = {baseline / 456:.2%}.")


def controls():
    for table, count, bits in (("controls", "variant", "correct_bits"),
                               ("boundaries", "condition", "bits")):
        subjects = groups(f"continuous/{table}_subjects.csv", "seconds", count)
        for row in rows(f"continuous/{table}.csv"):
            records = subjects[row["seconds"], row[count]]
            equal(sum(int(r["hits"]) for r in records), row["hits"], table)
            equal(sum(int(r[bits]) for r in records) / (32 * int(row["n"])), row["ba"], table)
            if table == "controls":
                for metric in ("suppression_db", "filter_change_pct"):
                    equal(fmean(float(r[metric]) for r in records), row[metric], metric)
    events = groups("continuous/boundaries.csv", "condition", "seconds")
    for r in rows("figures/operating_bc.csv"):
        [entry] = events[r["condition"], r["seconds"]]
        equal(r["hits"], entry["hits"], "Figure 6b,c")


def pooled(summary, people):
    n = sum(int(r["n"]) for r in people)
    equal(n, summary["n"], "Pooled trials")
    for count, rate, size in (("exact_count", "exact", 1), ("correct_bits", "ba", 32)):
        total = sum(int(r[count]) for r in people)
        equal(total, summary[count], count)
        equal(total / (size * n), summary[rate], rate)


def comparison():
    keys = ("dataset", "method", "budget", "seconds", "condition")
    subjects = groups("comparison/external_subjects.csv", *keys)
    external = {}
    for row in rows("comparison/external.csv"):
        k = itemgetter(*keys)(row)
        pooled(row, subjects[k])
        external[k] = row
    for row in rows("figures/comparison.csv"):
        entry = external[itemgetter(*keys)(row)]
        check(all(row[k] == entry[k] for k in row), "Figure 5 counts")
    aligned = groups("comparison/aligned_fidelity_subjects.csv", *keys[:3])
    for row in rows("comparison/aligned_fidelity.csv"):
        k = itemgetter(*keys[:3])(row)
        records = aligned[k]
        pooled(row, records)
        squared = sum(float(r["rmse"]) ** 2 * int(r["n"]) for r in records)
        equal(math.sqrt(squared / int(row["n"])), row["rmse"], "Pooled RMS")
        for metric in ("psnr_db", "waveform_correlation", "covariance_relative_error_pct"):
            equal(fmean(float(r[metric]) for r in records), row[metric], metric)
        for field in ("correct_bits", "exact_count"):
            equal(row[field], external[k + ("4", "clean")][field], "Table 4")
    for dataset, gain, combined in (("bci2a", 10.93, 937), ("physionet", 8.48, 219)):
        sparc, dsftan, rpw = [external[dataset, method, "0.06", "4", "channels_50"]
                              for method in ("sparc", "dsftan", "rpw")]
        delta = 100 * (int(sparc["correct_bits"]) - int(dsftan["correct_bits"])) / (32 * int(sparc["n"]))
        check(int(dsftan["correct_bits"]) >= int(rpw["correct_bits"]), "Baseline ranking")
        equal(round(delta, 2), gain, dataset)
        equal(external[dataset, "sparc", "0.06", "4", "combined"]["exact_count"], combined, dataset)
        print(f"4 s {dataset}: BA gain over DS-FTAN at 50% channel loss = {delta:.2f} pp.")
    subjects = groups("comparison/repeat_fixed_subjects.csv", "dataset", "strength", "repeat")
    runs = defaultdict(list)
    for row in rows("comparison/repeat_fixed_runs.csv"):
        key = (row["dataset"], row["strength"])
        pooled(row, subjects[key + (row["repeat"],)])
        runs[key].append(float(row["exact"]))
    for row in rows("comparison/repeat_fixed.csv"):
        rates = runs[row["dataset"], row["strength"]]
        equal(len(rates), 10, "Repetitions")
        equal(fmean(rates), row["exact_mean"], "Mean ER")
        equal(stdev(rates), row["exact_sd"], "ER standard deviation")


def utility():
    # These participant measurements were regenerated from the referenced EEG.
    by_dataset = groups("utility/fidelity_subjects.csv", "dataset")
    for row in rows("utility/fidelity.csv"):
        name = row["dataset"].split("_")[0]
        records = by_dataset[name]
        values = [float(r[row["metric"]]) for r in records]
        ids = (8, 9) if name == "bci2a" else PRIMARY
        check(tuple(int(r["subject"]) for r in records) == ids, "Fidelity cohort")
        check(all(r["strength"] == row["strength"] == "0.04" for r in records), "Fidelity RMS")
        equal(sum(int(r["n"]) for r in records), 1036 if name == "bci2a" else 286, name)
        equal(len(records), row["subjects"], row["metric"])
        equal(fmean(values), row["mean"], row["metric"])
        equal(stdev(values), row["subject_std"], row["metric"])
    corr = {r["dataset"]: float(r["mean"]) for r in rows("utility/fidelity.csv")
            if r["metric"] == "waveform_correlation"}
    check(set(corr) == {"bci2a_test", "physionet_test_R12"}
          and all(round(v, 4) == 0.9992 for v in corr.values()), "Reported waveform correlation")
    print(f"Recalculated mean waveform correlation: BCI2a {corr['bci2a_test']:.5f}, "
          f"PhysioNet {corr['physionet_test_R12']:.5f}.")
    seeds = groups("utility/utility_runs.csv", "dataset", "rms", "subject")
    display = groups("figures/utility_display.csv", "dataset", "subject")
    for row in rows("utility/utility.csv"):
        dataset, rms = row["dataset"], row["rms"]
        name, ids, agreement = (("BCI2a", (8, 9), 97.57) if dataset == "bci2a"
                                else ("PhysioNet", PRIMARY, 99.11))
        values = defaultdict(list)
        for sid in ids:
            records = seeds[dataset, rms, str(sid)]
            check(sorted(int(r["seed"]) for r in records) == [7, 42, 2026], "EEGNet seeds")
            for field in ("clean", "marked", "restored", "marked_agreement", "restored_agreement"):
                values[field].append(fmean(float(r[field]) for r in records))
            [plotted] = display[name, str(sid)]
            shift = 100 * (values["marked"][-1] - values["clean"][-1])
            equal(shift, plotted["marked_shift_" + rms], "Table S4")
        for field, measurements in values.items():
            equal(fmean(measurements), row[field], field)
        changes = [100 * (m - c) for c, m in zip(values["clean"], values["marked"])]
        equal(fmean(changes), row["marked_delta_pp"], "EEGNet accuracy change")
        if dataset == "physionet":
            low, high = interval(changes, "eegnet")
            equal(low, row["marked_delta_pp_ci_low"], "EEGNet CI lower")
            equal(high, row["marked_delta_pp_ci_high"], "EEGNet CI upper")
        if rms == "0.04":
            rate = 100 * fmean(values["marked_agreement"])
            equal(round(rate, 2), agreement, "EEGNet agreement")
            print(f"{name} EEGNet: agreement {rate:.2f}%, accuracy change {fmean(changes):+.2f} pp.")


if __name__ == "__main__":
    verify_manifest()
    recovery()
    controls()
    comparison()
    utility()
    print("All data and numerical checks passed.")
