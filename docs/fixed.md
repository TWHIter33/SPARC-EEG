# Reproduce four-second recovery and signal fidelity

The [fixed-epoch evaluator](../scripts/evaluate_fixed.py) runs SPARC-EEG on aligned, standardized test epochs. It covers the SPARC-EEG entries in Tables 4, 5 and S2, the fidelity measures in Table 6, and the C3 trace in Fig. 7. For the off-grid eight-second experiment, see [continuous EEG](stream.md).

## Prepare and run

Follow the [repository README](../README.md) to install the dependencies and obtain the recordings. Run the following from the repository root, replacing the two input paths with local directories.

```bash
python scripts/preprocess.py --bci-root /path/to/bci2a --physionet-root /path/to/eegmmidb --test-only
python scripts/evaluate_fixed.py --verify
```

The default cache is `data/cache`. To choose another location, pass the same `--cache-root` to both commands. For just one dataset, provide only its input directory during preprocessing and select `--dataset bci2a` or `--dataset physionet` during evaluation.

| Test set | Recordings | Epochs | Channels | First half retained | Combined test |
| --- | --- | ---: | ---: | ---: | ---: |
| BCI2a | S008–S009, both T and E | 1,036 | 22 | 11 | 13 |
| PhysioNet | S091–S109, R12 | 286 | 64 | 32 | 38 |

Each epoch contains 640 samples at 160 Hz. The BCI2a cache for watermark testing starts approximately three seconds after trial onset. The cue-aligned epochs used by EEGNet have a different start time.

## Outputs and checks

The evaluator writes to `outputs/fixed/` by default. Use `--output-dir` to keep separate runs.

| File | Contents |
| --- | --- |
| `recovery.csv`, `recovery_subjects.csv` | Pooled and participant-level counts and rates at RMS 0.06 for all nine conditions |
| `fidelity.csv`, `fidelity_subjects.csv` | Signal quality at RMS 0.06 and 0.04 before any receiver transformation |
| `round2_waveform.csv` | Optional `--waveform` output for Fig. 7. The first BCI2a test epoch (S008, T3), channel C3, contains 640 standardized samples. Keep this file local. |
| `repeat_fixed.csv` | Optional `--repeats` output with ten additional combined runs per dataset and strength, aggregated across all test epochs in each run |

After writing the outputs, `--verify` checks the trial counts, correct bits and complete recoveries against [the archived comparison](../research_data/comparison/external.csv). This check covers the main nine conditions. The optional ten runs have a [separate reference file](../research_data/comparison/repeat_fixed_runs.csv).

| Dataset | Condition | Correct bits | Complete reads |
| --- | --- | ---: | ---: |
| BCI2a | Clean | 33,152 / 33,152 | 1,036 / 1,036 |
| BCI2a | First half of channels retained | 33,148 / 33,152 | 1,032 / 1,036 |
| BCI2a | Combined | 32,583 / 33,152 | 937 / 1,036 |
| PhysioNet | Clean | 9,152 / 9,152 | 286 / 286 |
| PhysioNet | First half of channels retained | 9,152 / 9,152 | 286 / 286 |
| PhysioNet | Combined | 8,986 / 9,152 | 219 / 286 |

BA (`ba`) is the fraction of all transmitted bits read correctly. ER (`exact`) is the fraction of epochs with all 32 bits correct. Both columns range from zero to one. Signal metrics use an equal-weight average of the participant means, except that RMS pools squared errors across epochs before taking the square root. The paper uses each original epoch's peak-to-peak range for PSNR and the relative Frobenius norm for covariance error. Band-power errors are absolute changes in the percentage of power between 0.5 and 40 Hz.

## Reproduce the random draws

The default device is CUDA when available and CPU otherwise. The [fixed identifiers](../configs/fixed_messages.csv) preserve the two original CUDA draws as strings of 32 binary digits. The trial index restarts at zero for each dataset. The original PyTorch generators used seeds `91000 + i` for the matched comparison and `94000 + i` for fidelity and Fig. 7, where `i` counts unshuffled batches of 32 starting at zero. The following command also regenerates and checks both sets of identifiers.

```bash
python scripts/evaluate_fixed.py --device cuda --check-messages --verify --waveform --repeats
```

The seven single transformations are a 0.75-second circular shift, resampling to 80 Hz and back, 4–40 Hz filtering, Gaussian noise with standard deviation 0.08, two 80-sample zero masks, retention of the first half of channels, and average rereferencing.

The combined test applies a 0.43-second circular shift, resampling to 100 Hz and back, 4–40 Hz filtering, two 64-sample zero masks, average rereferencing, and retention of the first 60% of channels. Python's random generator starts at `7301 + i` for each batch. The masking-only condition consumes two position draws before the combined condition. Positions are shared within each batch and the two masks can overlap.

With `--repeats`, each epoch has its own positions. Each repeat reuses the same identifiers and masks at RMS 0.04 and 0.06. With dataset index `d` (0 for BCI2a, 1 for PhysioNet) and repeat `r` (0–9), the seed offset is `1000000*d + 10000*r`. Add this offset to `4100000 + i` for the identifier batch and to `6100000 + trial` for mask positions.

CPU and CUDA generate different Gaussian samples and new random identifiers. The CPU check therefore skips the noise-only row. Use CUDA to compare all nine conditions and the additional repeats with the published runs. Floating-point results can vary across hardware and library versions.

## External comparisons

The [comparison tables](../research_data/comparison/) include measurements for the two external methods. This release runs SPARC-EEG and supplies the external results and adaptation settings. Third-party code and baseline weights remain separate.

- DS-FTAN used a single-channel implementation trained on Fz for 20 epochs and then 10 more. At test time, each electrode carried the same identifier. We averaged bit probabilities across retained electrodes.
- [RPW-EEG](https://github.com/qintianyang/RPW-EEG/tree/a029a5c4650926905218af720191bd75ee141e48) used a 32-channel input at the first convolution following multiscale fusion. The training loop used 12 epochs followed by six with a frozen task classifier.

Both adaptations used 32 bits, the BCI2a training and validation splits, and seed 42. The second-stage checkpoint maximized validation BA minus 0.1 times RMS embedding error. The matched comparison rescales each baseline's residual across all electrodes and samples in an epoch to RMS 0.06. Rows marked `native` retain the original model amplitudes. SPARC-EEG sets its strength directly.
