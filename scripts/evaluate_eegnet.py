"""Train EEGNet on clean sessions and compare paired held-out predictions."""
from __future__ import annotations

import argparse
import csv
import sys
from collections import defaultdict
from pathlib import Path

import numpy as np
import torch
from threadpoolctl import threadpool_limits

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
from eegwm import load_pretrained
from eegwm.classifiers import EEGNetClassifier
from eegwm.data import CachedEEGDataset, SPLITS

SEEDS = (7, 42, 2026)
EPOCHS = 80
STRENGTHS = (0.02, 0.04)
DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")


def split_subject(dataset, subject, cache):
    def get(name, sessions):
        ds = CachedEEGDataset(name, subjects=[subject], sessions=sessions, cache_root=cache)
        if len(ds) == 0:
            raise ValueError(f"No trials for {name} S{subject:03d} {sessions}. Use preprocess.py --eegnet.")
        data = [ds[index] for index in range(len(ds))]
        x = np.stack([item["x"].numpy() for item in data]).astype(np.float64)
        return x, np.array([int(item["y"]) for item in data])

    if dataset == "bci2a":
        return tuple(get("bci2a_cue", [f"{letter}{i}" for i in range(3, 9)]) for letter in "TE")
    return get("physionet", ["R04", "R08"]), get("physionet", ["R12"])


def tensor(x):
    return torch.as_tensor(x, dtype=torch.float32, device=DEVICE)


def message(n, bits, seed):
    gen = torch.Generator(device=DEVICE).manual_seed(seed)
    return torch.randint(2, (n, bits), device=DEVICE, generator=gen).float()


def eegnet_predictor(x, y, seed):
    """Fit a new network per subject. Fixed schedule, no selection on the test session."""
    torch.manual_seed(seed)
    net = EEGNetClassifier(x.shape[1], len(np.unique(y))).to(DEVICE)
    optimizer = torch.optim.AdamW(net.parameters(), lr=.001, weight_decay=.001)
    schedule = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=EPOCHS)
    train = tensor(x)
    labels = torch.as_tensor(y, device=DEVICE, dtype=torch.long)
    n_batches = (len(y) + 31)//32
    for _ in range(EPOCHS):
        for idx in torch.randperm(len(y), device=DEVICE).chunk(n_batches):
            optimizer.zero_grad(set_to_none=True)
            loss = torch.nn.functional.cross_entropy(net(train[idx]), labels[idx])
            loss.backward()
            optimizer.step()
        schedule.step()
    net.eval()

    @torch.inference_mode()
    def predict(samples):
        return torch.cat([net(b).argmax(1) for b in tensor(samples).split(64)]).cpu().numpy()
    return predict


def metrics(y, ref, out):
    ok, new = ref == y, out == y
    def balanced(correct):
        return np.mean([correct[y == label].mean() for label in np.unique(y)])
    return dict(clean=ok.mean(), marked=new.mean(), delta_pp=100*(new.mean()-ok.mean()),
                clean_balanced=balanced(ok), marked_balanced=balanced(new), agreement=(ref == out).mean(),
                lost_n=int((ok & ~new).sum()), gained_n=int((~ok & new).sum()),
                changed_n=int((out != ref).sum()))


@torch.inference_mode()
def receive(model, x, subject, strength):
    model.encoder.embedding_strength.fill_(strength)
    marked, restored, scores = [], [], []
    for start in range(0, len(x), 32):
        batch = tensor(x[start:start+32])
        target = message(len(batch), 32, 95000 + subject + start)
        signal = model.embed(batch, target)[0]
        recovered, logits, decoded = model.verify_and_restore(signal)
        if not torch.isfinite(logits).all():
            raise ValueError("Invalid receiver output")
        scores.append((decoded == target).sum(1))
        marked.append(signal)
        restored.append(recovered)
    correct = torch.cat(scores).cpu().numpy()
    signals = [torch.cat(items).cpu().double().numpy() for items in (marked, restored)]
    packet = dict(ba=correct.mean()/32, exact=(correct == 32).mean(),
                  hits=int((correct == 32).sum()), marked_rmse=np.sqrt(np.mean((signals[0]-x)**2)),
                  restored_rmse=np.sqrt(np.mean((signals[1]-x)**2)))
    return signals, packet


def summary(rows):
    keys = ["dataset", "window", "classifier", "rms"]
    fields = list(rows[0])[list(rows[0]).index("ba"):]
    groups = defaultdict(lambda: defaultdict(list))
    for row in rows:
        groups[tuple(row[k] for k in keys)][row["subject"]].append(row)
    output = []
    for group, people in groups.items():
        n_seeds = len(SEEDS)
        assert all(len(v) == n_seeds for v in people.values())
        item = dict(zip(keys, group), subjects=len(people), seeds=n_seeds,
                    train_n=sum(v[0]["train_n"] for v in people.values()),
                    test_n=sum(v[0]["test_n"] for v in people.values()))
        for field in fields:
            values = np.array([np.mean([r[field] for r in v]) for v in people.values()])
            item[field] = int(values.sum()) if field == "hits" else values.mean()
            if field.endswith("_delta_pp"):
                low, high = "", ""
                if len(values) >= 10:
                    rng = np.random.default_rng(9237)
                    draws = rng.choice(values, (20000, len(values))).mean(axis=1)
                    low, high = np.percentile(draws, (2.5, 97.5))
                item[field+"_ci_low"] = low
                item[field+"_ci_high"] = high
        output.append(item)
    return output


def write_csv(path, rows):
    keys = list(dict.fromkeys(key for row in rows for key in row))
    with path.open("w", encoding="utf-8", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=keys, lineterminator="\n")
        writer.writeheader()
        writer.writerows(rows)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--cache-root", type=Path, default=ROOT / "data/cache")
    parser.add_argument("--output-dir", type=Path, default=ROOT / "outputs/eegnet")
    parser.add_argument("--dataset", choices=["bci2a", "physionet", "both"], default="both")
    args = parser.parse_args()
    args.output_dir.mkdir(exist_ok=True, parents=True)
    torch.set_num_threads(3)
    torch.backends.cudnn.benchmark = False
    torch.backends.cudnn.deterministic = True
    model = load_pretrained(DEVICE)
    rows = []
    print(f"Device {DEVICE}, PyTorch {torch.__version__}, {EPOCHS} epochs, seeds {SEEDS}")
    for dataset, window in (("bci2a", "2-6s"), ("physionet", "R12")):
        if args.dataset not in ("both", dataset):
            continue
        for subject in SPLITS[dataset]["test"]:
            (tx, ty), (x, y) = split_subject(dataset, subject, args.cache_root)
            print(f"{dataset} S{subject:03d}: {len(ty)} training and {len(y)} test trials", flush=True)
            np.testing.assert_array_equal(np.unique(y), np.unique(ty))
            pairs = {s: receive(model, x, subject, s) for s in STRENGTHS}
            for seed in SEEDS:
                predict = eegnet_predictor(tx, ty, seed)
                ref = predict(x)
                for rms, (signals, packet) in pairs.items():
                    direct, restored = [metrics(y, ref, predict(signal)) for signal in signals]
                    row = dict(dataset=dataset, window=window, subject=subject, train_n=len(ty),
                               test_n=len(y), classifier="eegnet_style", seed=seed, rms=rms, **packet,
                               clean=direct["clean"], clean_balanced=direct["clean_balanced"])
                    for stage, result in (("marked", direct), ("restored", restored)):
                        row[stage] = result["marked"]
                        row[stage+"_agreement"] = result["agreement"]
                        row[stage+"_balanced"] = result["marked_balanced"]
                        row[stage+"_delta_pp"] = result["delta_pp"]
                    rows.append(row)
    pooled = summary(rows)
    write_csv(args.output_dir / "utility_runs.csv", rows)
    write_csv(args.output_dir / "utility.csv", pooled)
    for row in pooled:
        print(f"{row['dataset']} RMS={row['rms']:.2f} "
              f"clean={row['clean']:.2%} marked={row['marked']:.2%} "
              f"agreement={row['marked_agreement']:.2%}")


if __name__ == "__main__":
    with threadpool_limits(limits=2):
        main()
