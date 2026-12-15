# SPARC-EEG analysis data

These files support *SPARC-EEG: A robust watermarking framework for continuous EEG via temporal coherent accumulation and residual spatial whitening*. They contain participant assignments, sampling plans, correct-bit counts, summary statistics and the numerical inputs for the data plots. Participant numbers use the identifiers in the source datasets. No EEG traces or third-party implementations are included. The repository supplies random test messages separately in the fixed-epoch configuration and the continuous evaluation script.

## Recalculate the main results

From the repository root, run the following command with Python 3.9 or later.

```sh
python research_data/verify.py
```

The verifier runs offline with the standard library. It checks the SHA-256 digest of every data file, reconstructs primary recovery rates from individual windows, recomputes the two eight-second participant bootstrap intervals, and checks paired receiver changes, baseline comparisons, repeated runs and EEGNet agreement. It also recomputes all 16 fidelity means and sample standard deviations across participants. Calculating correlations directly from the signals or rerunning a decoder requires the source EEG.

| Outcome | BCI2a | PhysioNet |
| --- | ---: | ---: |
| Eight-second primary recovery, uniform magnitude averaging | — | 42/456 (9.21%) |
| Eight-second primary recovery, SPARC-EEG | — | 448/456 (98.25%) |
| Eight-second independent recovery, SPARC-EEG | — | 173/180 (96.11%) |
| Four-second BA gain over DS-FTAN with 50% channel loss | 10.93 pp | 8.48 pp |
| Mean waveform correlation at strength 0.04 | 0.99920 | 0.99920 |
| EEGNet agreement at strength 0.04 | 97.57% | 99.11% |

The eight-second rows use the combined continuous transformation at strength 0.04. The four-second BA comparison uses strength 0.06.

## Paper map

Paths in this table are relative to this directory. The main [repository instructions](../README.md) describe how to obtain the recordings and run the method.

| Paper item | Inputs and selection |
| --- | --- |
| Figures 1–3 and Table 1 | [Study protocol](protocol/study.json), [primary](protocol/primary_windows.csv) and [independent](protocol/independent_windows.csv) starts. The diagrams illustrate the method and EEGNet evaluation. Example traces belong to the source recordings. |
| Figure 4 and Table 2 | [Paired eight-second reads](figures/recovery_pairs.csv), [transitions](figures/recovery_transitions.csv), [primary](figures/recovery_ac.csv) and [independent](figures/recovery_b.csv) duration curves, [intervals](figures/recovery_intervals.csv). See [ablation totals](continuous/spatial_ablation.csv), [paired effects](continuous/spatial_ablation_effects.csv) and [independent participant counts](continuous/nonoverlap_subjects.csv). |
| Table 3 | [Spatial filters](continuous/controls.csv) and [participant measures](continuous/controls_subjects.csv). Read counts use four and eight seconds. Suppression and filter change use eight seconds. |
| Figure 5 and Tables 4, 5, S2 | [Matched comparison](figures/comparison.csv), [external results](comparison/external.csv) and [participant results](comparison/external_subjects.csv). Table 4 uses [aligned fidelity](comparison/aligned_fidelity.csv) and its [participant measures](comparison/aligned_fidelity_subjects.csv). The ten additional combined runs have separate [totals](comparison/repeat_fixed.csv), [runs](comparison/repeat_fixed_runs.csv) and [participant counts](comparison/repeat_fixed_subjects.csv). |
| Figure 6 and Table S1 | [Strength by duration](figures/operating_a.csv), [gaps and clock errors](figures/operating_bc.csv), [modeled lag](figures/clock_lag.csv), [all controls](continuous/boundaries.csv) and [participant counts](continuous/boundaries_subjects.csv). [Electrode identity](continuous/electrode_indices.csv) compares the same retained signals at original and reassigned indices. |
| Figure 7 | Generate the standardized C3 trace locally from the first retained BCI2a test epoch of participant 8, session T. See the command below. |
| Figure 8 and Tables 6, S4 | [Signal fidelity](utility/fidelity.csv), [participant metrics](utility/fidelity_subjects.csv), [EEGNet runs](utility/utility_runs.csv), [group means](utility/utility.csv), [plot inputs](figures/utility.csv) and [participant display values](figures/utility_display.csv). Table 6 uses strength 0.04. |
| Table S3 | [Decoding times](continuous/timing.csv) and hit counts in [stream summaries](continuous/stream.csv). Hardware, precision and timing boundaries are in the study protocol. |

After preparing BCI2a as described in the repository instructions, run the following from the repository root for Figure 7.

```sh
python scripts/evaluate_fixed.py --dataset bci2a --device cuda --waveform
```

The local output is `outputs/fixed/round2_waveform.csv`. The 640 samples represent four seconds at 160 Hz. The example uses message seed 94000 and strength 0.04. The two magnified intervals span 0.6–1.0 s and 1.8–2.2 s.

## Reading the data

CSV files use UTF-8, a header row and commas. A `.csv.gz` file is a gzip-compressed CSV. Empty cells denote an unmeasured variant or an inapplicable field. [manifest.json](manifest.json) lists the stored byte length, SHA-256 and CSV row count for each data file. Hashes cover the original bytes, including gzip compression where used.

### Continuous reception

- [windows.csv.gz](continuous/windows.csv.gz) holds 91,200 rows across 200 experimental conditions. Each row represents one window in one condition. The same underlying segment appears in several conditions. The key is `seed, draw, strength, seconds, condition, subject, start_sample`.
- Use seed 42, draw 0, strength 0.04, eight seconds and `combined_known_ids` to obtain the 456 primary rows. Each receiver column gives an integer from 0 to 32. A value of 32 means exact recovery. `magnitude` and `coherent` use uniform weights. The suffix `_whitened` indicates residual spatial whitening with loading 0.01. Additional numeric suffixes give alternative loading values. Each two-second excerpt has one frame and uses the same decision across variants.
- `seed` selects the training run. A new `draw` changes the identifier and electrode subset while preserving starts. In [stream.csv](continuous/stream.csv), `old_*` denotes uniform magnitude averaging and `new_*` denotes the listed receiver. `gained` and `lost` count paired changes in exact recovery.
- Starts are zero-based sample positions on the resampled **160 Hz** timeline. The original R12 rate was 128 Hz for participants 88, 92 and 100. All other R12 recordings in these tests used 160 Hz. The interval from each start extends for `160 × seconds` samples, excluding the end. Primary starts can overlap. Independent starts tile a 96-second interval after calibration and a random offset. They are disjoint within each duration. [Independent totals](continuous/nonoverlap.csv) include the unmarked strength-zero control.
- The combined operation retains 32 of 64 electrodes, rereferences to their average and downsamples to 80 Hz. In `*_known_ids` conditions, retained electrodes keep their original positions. In `*_reindexed`, positions are reassigned consecutively. A 100 ms gap removes eight received samples. `zero_100ms` fills the gap in place. `close_100ms` joins the two sides and pads the end. Clock errors are in parts per million.
- The control labels `uniform`, `diagonal`, `unseparated` and `residual` refer to uniform weights, residual variances, full-frame second moments and residual covariance. Suppression is the reduction in projected background energy relative to uniform weights, in dB. Filter change is the relative norm change after embedding, in percent.

### Aligned trials and baselines

- `n` counts epochs or excerpts. Bit accuracy (BA) is `correct_bits / (32 × n)`. Exact recovery (ER) is `exact_count / n`, also stored as `hits / n`. In `boundaries_subjects.csv`, `bits` counts correctly recovered bits. In the external comparison, `bits` gives the payload length. Rates are fractions unless a column explicitly gives percent or percentage points (pp).
- `sparc`, `dsftan` and `rpw` label SPARC-EEG, DS-FTAN and RPW-EEG. `budget` gives matched RMS strength or `native` for an unscaled baseline. The archive includes the matched four-second tests, matched eight-second R12 comparisons and native untransformed controls. `clean` means no reception transformation after embedding.
- For fixed epochs, `channels_50` keeps the first half of the electrodes. `packet_25` applies two 80-sample masks and `resample_50` resamples to 80 Hz and back. The combined test applies a 0.43 s circular shift, resampling to 100 Hz and back, 4–40 Hz filtering, two 64-sample masks, average rereferencing and retention of the first 60% of electrodes. Baseline comparisons share mask locations within each batch. Repeated tests draw them independently per trial, pairing draws across strengths. Their standard deviations use nine degrees of freedom.
- Recovery pools fixed-trial counts. Continuous groups contribute equal window counts per participant at a given duration. Table 4 uses the square root of pooled mean squared error for RMS and participant means for correlation, PSNR and covariance error. Use `aligned_fidelity.csv` for those participant means. The external comparison's PSNR is trial-weighted. PSNR uses the original epoch's peak-to-peak range.

### Fidelity, EEGNet and uncertainty

The participant fidelity table was regenerated by the released fixed evaluator on CUDA at RMS 0.04. The means and sample standard deviations match the archived paper summaries. Fidelity uses 1,036 BCI2a epochs and 286 PhysioNet epochs. The BCI2a classification test uses 535 session E trials. PhysioNet classification uses the 286 R12 trials. EEGNet accuracy references task labels. Agreement references predictions on the corresponding clean trials. `marked` denotes watermarked EEG and `restored` denotes subtraction of the carrier reconstructed from decoded bits using the known strength and frame origin. Average seeds 7, 42 and 2026 within each participant, then weight participants equally. The three seeds reuse the same trials.

The files `protocol/bootstrap_*.csv.gz` contain the multiplicities of each participant in 20,000 resamples. Column names are participant numbers. To obtain an interval, weight participant rates or paired differences by each row, divide by its sum and take the 2.5th and 97.5th percentiles with linear interpolation. The sampling plans were reconstructed from NumPy's `default_rng(seed).integers(0, n, (20000, n))` in ascending participant order. The recovery seed is 20261213 and the PhysioNet EEGNet seed is 9237. The two BCI2a test participants are summarized descriptively.
