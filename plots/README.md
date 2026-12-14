# Quantitative figures

From the repository root, run the following command with NumPy, pandas and Matplotlib installed. Matplotlib includes the DejaVu fallback font and uses Pillow for PNG export.

```bash
python plots/render.py
```

This renders Figures 4, 5, 6 and 8 from the published measurements in [research_data/figures](../research_data/figures/). Plotting these measurements requires no model weights, EEG recordings or training runs. Each figure is saved as a vector PDF, editable SVG and PNG in `outputs/figures/`. Rerunning the command replaces the corresponding exports. The original lettering uses Times New Roman. The renderer falls back to Liberation Serif or DejaVu Serif when needed.

Matplotlib versions and fonts can slightly change text placement and rasterization. The manuscript exports used Matplotlib 3.9.4 for Figures 4–6 and 3.10.0 for Figures 7–8. The original Figure 7 trace came from CUDA inference.

| Figure | Output stem | Inputs |
| --- | --- | --- |
| 4 | `recovery` | `recovery_ac.csv`, `recovery_b.csv`, `recovery_pairs.csv` |
| 5 | `comparison` | `comparison.csv` |
| 6 | `operating` | `operating_a.csv`, `operating_bc.csv` |
| 7 | `waveform` | Local BCI2a trace generated below |
| 8 | `utility` | `utility.csv` |

Figure 4 uses a paired comparison on the same 456 excerpts and 20,000 participant bootstrap samples (seed 20261213) for the duration curves. Figure 5 derives percentages from correct-bit and complete-read counts. Figure 6 uses all 20 strength and duration combinations and six timing conditions at four durations. Figure 8 averages the three EEGNet training seeds within each participant before computing group means. The renderer cross-checks derived intervals, transitions and timing offsets against the supplied CSVs.

## Include Figure 7

The repository omits the EEG samples used in this figure. After preparing the BCI2a cache as described in the [repository README](../README.md), generate the waveform on your machine and render all five figures.

```bash
python scripts/evaluate_fixed.py --dataset bci2a --waveform
python plots/render.py --waveform
```

The default input is `outputs/fixed/round2_waveform.csv`. If you used a different output directory, pass the file explicitly with `python plots/render.py --waveform /path/to/round2_waveform.csv`. The plot overlays the original and marked C3 signals from the first retained S008 T3 trial and shows their pointwise difference. It preserves all 640 samples. Keep this CSV and the resulting waveform plots local.
