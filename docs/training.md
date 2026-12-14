# Training and downstream evaluation

The [main instructions](../README.md) describe the environment and recording sources. The watermark and the downstream classifier use separate training protocols. The pretrained watermark suffices for the recovery and EEGNet experiments.

## Train the watermark

Obtain all 18 BCI2a MAT recordings. From the repository root, run

```bash
python scripts/preprocess.py --bci-root data/bci2a
python scripts/train.py --config configs/train.json
```

The cache contains artifact-free trials from T and E. Participants 1–6 provide 3,112 training epochs and participant 7 provides 548 validation epochs. Participants 8–9 provide 1,036 test epochs. The optimizer uses only the training split. Checkpoint selection uses only participant 7. The PhysioNet recordings play no role in this training run.

The [training configuration](../configs/train.json) uses seed 42, 32 examples per batch, 15 epochs and AdamW with cosine learning rate decay. The first three epochs use clean data. The training code ramps up random transformations afterwards. The selection score averages validation bit accuracy on clean epochs, epochs with the first half of the channels retained, and the combined fixed transformation.

The training receiver uses `magnitude`. The paper compares receiver rules on the **same frozen parameters**. Inference switches to `coherent_whitened`, folds the frames and uses residual covariance with 1% diagonal loading. The model has 4,288 trainable parameters. The released run selected epoch 3.

Outputs are `outputs/training/bci2a_s42/best.pt`, `last.pt`, `metrics.jsonl` and a configuration copy. The new run leaves the released checkpoint unchanged. For a different seed, change both `seed` and `run_name` in a copy of the JSON. Use `--cache-root` and `--output-dir` to change the training paths. Exact optimization results can depend on the device and libraries.

### Inspect a trained model

Run the following Python from the repository root. Each checkpoint contains a state dictionary under `model`. Select the receiver explicitly when loading a training configuration.

```python
import sys
import torch

sys.path.insert(0, "src")
from eegwm import build_model, load_pretrained

run = torch.load("outputs/training/bci2a_s42/best.pt",
                 map_location="cpu", weights_only=True)
model = build_model({**run["config"], "accumulation": "coherent_whitened"})
model.load_state_dict(run["model"], strict=True)
model.eval()
reference = load_pretrained().state_dict()
print("Selected epoch", run["epoch"])
print("All state tensors identical", all(
    torch.equal(value, reference[key]) for key, value in model.state_dict().items()
))
```

The two checkpoint files may have different whole-file hashes because the saved training metadata differs. The released model's SHA-256 is in [paper_receiver.json](../configs/paper_receiver.json).

## Reproduce EEGNet agreement

```bash
python scripts/preprocess.py --bci-root data/bci2a --physionet-root data/eegmmidb --test-only --eegnet
python scripts/evaluate_eegnet.py
```

Use `--dataset bci2a` or `--dataset physionet` on the evaluator to run one cohort. The preprocessing command accepts a single input root. Preprocessing with `--eegnet` adds the cue-aligned BCI2a cache and includes the R04 and R08 PhysioNet training runs. A new PhysioNet preprocessing run without that flag regenerates the selected cache using R12 alone.

| Cohort | Clean training set | Paired evaluation set | Trials, train / test |
| --- | --- | --- | ---: |
| BCI2a, 8–9 | Session T | Session E | 501 / 535 |
| PhysioNet, 91–109 | R04 and R08 | R12 | 569 / 286 |

BCI2a watermark training and fixed evaluation use the historical sample convention `int(trial) + 3 × fs`, approximately three seconds after onset. EEGNet uses `int(trial) − 1 + 2 × fs` to start at the cue, with MATLAB's one-based onset converted to zero-based indexing. Both windows last four seconds. The PhysioNet task epochs begin at T1 or T2 annotations. The script bandpass filters each epoch at 0.5–45 Hz and resamples to 160 Hz when necessary. It standardizes each electrode within each epoch and clips at ±8.

For each participant, [EEGNet](../src/eegwm/classifiers.py) is trained for 80 epochs independently at seeds 7, 42 and 2026. The same fitted network predicts the unmarked, marked and carrier-subtracted versions of every test trial. Carrier subtraction here assumes aligned trials and known embedding strength. Agreement measures the fraction of marked predictions matching the corresponding clean predictions. Accuracy uses the task labels. Both are averaged first across seeds within a participant, then equally across participants.

| RMS 0.04 | Clean accuracy | Marked accuracy | Prediction agreement |
| --- | ---: | ---: | ---: |
| BCI2a | 67.20% | 66.70% | 97.57% |
| PhysioNet | 57.15% | 57.34% | 99.11% |

The reference run used CUDA with deterministic cuDNN settings. Changes in hardware and random number generation can affect newly trained classifiers. Compare `outputs/eegnet/utility_runs.csv` and `utility.csv` with the [archived runs](../research_data/utility/utility_runs.csv) and [group estimates](../research_data/utility/utility.csv). For an offline check using the archived results, run `python research_data/verify.py`.
