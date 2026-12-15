# SPARC-EEG

**SPARC-EEG: A robust watermarking framework for continuous EEG via temporal coherent accumulation and residual spatial whitening**

SPARC-EEG embeds a repeated 32-bit identifier in multichannel EEG. Each bit selects one of two adjacent frequencies. Electrode-specific phases let the receiver combine the retained channels. The receiver averages aligned samples across two-second frames and estimates a spatial filter from the frame residuals. Decoding uses the received excerpt, its sampling rate and the original electrode positions. The excerpt can start inside a frame.

[Run on continuous EEG](docs/stream.md) · [Run on four-second trials](docs/fixed.md) · [Training and EEGNet](docs/training.md) · [Research data and figure index](research_data/README.md)

## Main result

At embedding RMS 0.04, each eight-second PhysioNet R12 excerpt underwent 50% channel removal, average rereferencing and downsampling to 80 Hz. A successful read requires all 32 bits to match.

| Receiver | Primary group · 19 participants | Independent group · 15 participants |
| --- | ---: | ---: |
| Uniform magnitude averaging | 42/456 (9.21%) | 27/180 (15.00%) |
| Uniform coherent accumulation | 103/456 (22.59%) | 50/180 (27.78%) |
| **SPARC-EEG** | **448/456 (98.25%)** | **173/180 (96.11%)** |

The primary excerpts can overlap. The independent excerpts are disjoint within each record. The [continuous protocol](docs/stream.md) also includes the spatial-only ablation.

## Start without downloading EEG

Run commands from the repository root. The first command needs only the Python standard library. It checks the data hashes and recalculates the main estimates from the released counts.

```bash
python research_data/verify.py
```

For model inference, use a clean Python 3.10 environment. The reference system used Python 3.10.20 and PyTorch 2.11.0 with CUDA 12.8. CPU inference works for the demo and both recovery experiments. To use a GPU, install the corresponding PyTorch 2.11.0 build first.

```bash
python -m pip install -r requirements.txt
python examples/quickstart.py
python -m unittest discover -s tests
```

The [demo](examples/quickstart.py) generates a synthetic background, embeds a message, takes a misaligned excerpt and recovers 32/32 bits after the combined transformation. It checks the implementation. The table above uses real EEG.

## Reproduce the experiments

Obtain source recordings from the original repositories and retain the original filenames and channel order. The commands below assume an optional local `data/` directory. Replace the two input paths with your own recording directories if needed.

| Source | Files needed |
| --- | --- |
| [PhysioNet EEGMMIDB 1.0.0](https://physionet.org/content/eegmmidb/1.0.0/) | Continuous test uses `S076/S076R12.edf` through `S109/S109R12.edf`. Fixed trials use R12 for S091–S109. EEGNet also uses R04 and R08 for those 19 participants. |
| [BCI Competition IV 2a](https://www.bbci.de/competition/iv/) · [Graz MAT recordings, BNCI 001-2014](https://bnci-horizon-2020.eu/database/data-sets) | Use the four-class motor imagery MAT files with a `data` field. For evaluation obtain `A08T.mat`, `A08E.mat`, `A09T.mat` and `A09E.mat`. Training also needs T and E files for participants 01–07. |

### 1. Recover identifiers from continuous recordings

The evaluator reads raw EDF files directly. It uses the [released checkpoint](pretrained/sparc_eeg.pt) and verifies the computed counts against the paper.

```bash
python scripts/evaluate_stream.py --data-root data/eegmmidb --verify
```

### 2. Evaluate fixed trials, fidelity and EEGNet

```bash
python scripts/preprocess.py --bci-root data/bci2a --physionet-root data/eegmmidb --test-only --eegnet
python scripts/evaluate_fixed.py --verify --repeats --waveform
python scripts/evaluate_eegnet.py
```

The fixed comparison uses RMS 0.06. Fidelity and EEGNet agreement in the abstract use RMS 0.04. The EEGNet script trains a classifier for each participant and seed. To run only the fixed comparison, omit `--eegnet` and the last command. The [fixed protocol](docs/fixed.md) describes the CUDA noise draw and the CPU verification scope. See [training](docs/training.md) to fit the watermark from scratch.

### 3. Rebuild the data plots

```bash
python plots/render.py
```

The default renders Figures 4, 5, 6 and 8 from the [plot inputs](research_data/figures/). Add `--waveform` after running the fixed evaluator with `--waveform` to include Figure 7. Figures 1–3 are schematics. See the [plotting notes](plots/README.md) for font and Matplotlib versions. All generated results go under `outputs/` by default. The recording cache stays in `data/cache/`. Both directories are ignored by Git.

## What is included

- [Method](src/eegwm/models.py) and [inference settings](configs/paper_receiver.json). The loader checks the model SHA-256 and selects `coherent_whitened`. Model inputs have shape `[batch, electrodes, time]`. Use a Boolean mask of shape `[batch, electrodes]` and preserve the original positions of retained electrodes. Use a constant identifier throughout the excerpt.
- [Research data](research_data/README.md) with participant splits, start samples, recovery counts, external comparisons, timing, classification results, resampling plans and a figure-by-figure index. The released code reruns the main SPARC-EEG experiments. The supplementary sensitivity sweeps and timing measurements are supplied as results.
- [Baseline protocols](docs/fixed.md#external-comparisons) and [numerical comparisons](research_data/comparison/) for DS-FTAN and RPW-EEG. Third-party implementations and checkpoints remain with their respective sources.

The original recordings and real EEG traces are excluded. Please cite the dataset providers when using their data and follow their published terms. To identify the exact code and analysis data used in a replication, record the Git commit and retain the [data manifest](research_data/manifest.json).

## Rights

All rights reserved. The code, trained model, documentation and derived analysis data are publicly available for viewing and download. No additional permission to reuse, modify or redistribute these materials is granted. Rights under applicable law and GitHub's terms remain unaffected. The source EEG recordings are governed by their providers' terms.

The PhysioNet results were derived from Gerwin Schalk's [EEG Motor Movement/Imagery Dataset, version 1.0.0](https://doi.org/10.13026/C28G6P) (2009), available under the [Open Data Commons Attribution License v1.0](https://physionet.org/content/eegmmidb/view-license/1.0.0/).

We thank the Laboratory of Brain-Computer Interfaces at Graz University of Technology for recording and sharing [BCI Competition IV dataset 2a](https://www.bbci.de/competition/iv/desc_2a.pdf). Publications analyzing these recordings should credit the recording group and cite at least one paper listed in the dataset description, such as [Brunner et al. (2007)](https://doi.org/10.1016/j.patrec.2007.01.002). See the [competition's download conditions](https://www.bbci.de/competition/iv/#download).
