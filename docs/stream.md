# Reproduce eight-second recovery on continuous EEG

This experiment tests 32-bit recovery from PhysioNet EEGMMIDB excerpts that start inside an embedding frame. It covers the paper’s primary and independent cohorts, Fig. 4 at eight seconds, and the four receiver combinations in Table 2. It uses the released seed-42 weights. Training data and the external baseline implementations are unnecessary for this experiment.

## Inputs

Install the dependencies in the [repository README](../README.md). Obtain the R12 EDF recordings from [PhysioNet EEG Motor Movement/Imagery Dataset, version 1.0.0](https://physionet.org/content/eegmmidb/1.0.0/). Keep the original channel order and filenames. Only run 12 is needed.

| Cohort | Participants | Files | Windows per participant |
| --- | --- | ---: | ---: |
| Primary | S091–S109 | 19 | 24, overlap allowed |
| Independent | S076–S090 | 15 | 12, disjoint |

Point `--data-root` at a directory containing the uncompressed EDF files, for example `eegmmidb/S091/S091R12.edf`. The script searches recursively and rejects duplicate copies of a required recording. If using a subset, select the entire corresponding cohort.

## Run

Run these commands from the repository root, replacing the example dataset directory with your own.

```bash
python scripts/evaluate_stream.py --data-root /path/to/eegmmidb --verify
```

The default device is CUDA when available and CPU otherwise. For a CPU run on the independent group alone, use a separate output directory to keep the full results.

```bash
python scripts/evaluate_stream.py --data-root /path/to/eegmmidb --cohort independent --device cpu --output-dir outputs/independent --verify
```

The other cohort options are `primary` and `both` (default). `--verify` compares the computed numbers of complete reads and correct bits to the reference counts after inference. On a mismatch it exits with a nonzero status and leaves the outputs available for inspection.

## Expected results

A complete read requires all 32 bits to match the embedded identifier. ER is the percentage of complete reads. BA is the percentage of correctly decoded bits.

| Cohort | Receiver | Complete reads | ER | BA |
| --- | --- | ---: | ---: | ---: |
| Primary | `magnitude` | 42/456 | 9.21% | 87.05% |
| Primary | `coherent` | 103/456 | 22.59% | 92.47% |
| Primary | `magnitude_whitened` | 427/456 | 93.64% | 99.76% |
| Primary | `coherent_whitened` | **448/456** | **98.25%** | **99.95%** |
| Independent | `magnitude` | 27/180 | 15.00% | 87.93% |
| Independent | `coherent` | 50/180 | 27.78% | 93.07% |
| Independent | `coherent_whitened` | **173/180** | **96.11%** | **99.88%** |

The `magnitude_whitened` ablation uses the same residual spatial weights as the main receiver, then averages magnitudes over frames. The independent experiment uses the three receivers reported in the paper.

## Protocol

1. Filter the entire recording at its native rate with a fourth-order Butterworth bandpass (0.5–45 Hz, forward and backward). Convert 128 Hz runs to 160 Hz by polyphase resampling. Standardize each electrode using its first eight seconds and clip to [−8, 8].
2. Embed one random 32-bit message repeatedly across the recording at RMS 0.04. Use eight-second processing chunks, each spanning four complete two-second carrier periods. Extract excerpts only after embedding.
3. For the primary group, sample 24 distinct starts and shift any frame-aligned start forward by one sample. For the independent group, skip the calibration interval, add a random offset of 1–319 samples, then partition the next 96 seconds into disjoint excerpts.
4. Retain the same randomly selected 32 electrodes for all excerpts from one recording. Subtract the retained-electrode mean, preserve original electrode indices and downsample to 80 Hz by linear interpolation. Give each receiver the same signal, mask and sampling rate. Only scoring uses the target message.
5. Average recovery rates over participants. Compute 95% percentile intervals from 20,000 participant bootstrap samples (NumPy seed 20261213), preserving receiver pairings. The main ER intervals are 96.49–99.56% and 92.22–99.44%, respectively.

The table gives generator seeds for numeric subject ID `s`. The primary formula includes the original index 2 for RMS 0.04 in the strength sweep and the 1,280-sample excerpt length.

| Input | Primary | Independent | Generator |
| --- | --- | --- | --- |
| Message | `110000 + s` | `325000 + s` | PyTorch CUDA |
| Window starts | `120000 + 101*s + 17*2 + 1280` | `324000 + s` | NumPy default_rng |
| Retained electrodes | `130000 + s` | `326000 + s` | PyTorch CPU randperm |

CPU and CUDA random generators can produce different bits for the same seed. The script includes the original 34 synthetic identifiers as eight-digit hexadecimal values, most significant bit first. On CUDA it also checks each identifier against its seeded draw. All devices use the same stored messages. The decoder has no access to those values.

## Outputs

Each invocation replaces three files under `outputs/stream/` or the specified `--output-dir`.

- `summary.csv` contains complete reads, total correct bits, BA, ER, bootstrap intervals and paired ER gains relative to uniform magnitude averaging. Columns ending in `_pct` use percent, and `_pp` denotes percentage points.
- `windows.csv` gives the number of correct bits (0–32) per excerpt and receiver. Starts are zero-based sample indices at 160 Hz. A blank ablation value means the receiver was omitted for that cohort.
- `protocol.json` records the settings, software versions, original recording hashes, native rates, window indices, messages, seeds and retained electrode indices. It contains no EEG samples.

If counts differ, check the source EDF version, input channel order, participant range and installed package versions. Keep the raw input files unchanged. Small numerical differences across libraries or devices can affect decisions near zero.
