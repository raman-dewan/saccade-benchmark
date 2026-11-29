# saccade-benchmark

[![CI](https://github.com/raman-dewan/saccade-benchmark/actions/workflows/ci.yml/badge.svg)](https://github.com/raman-dewan/saccade-benchmark/actions/workflows/ci.yml)

Benchmarking saccade/fixation detection algorithms against expert human labels, and asking:
**does temporal filtering (Savitzky–Golay vs a Kalman filter + RTS smoother) improve saccade detection when
eye-tracking data are noisy or sampled at low rates, as with low-cost trackers?**

Everything (loader, detectors, metrics, filters) is implemented from scratch with NumPy/SciPy, with tests on
synthetic signals with known saccades.

## Short answer

* **At 500 Hz and 250 Hz, yes — a lot, once noise is non-trivial.** With 0.4° (SD) of added noise at 500 Hz,
  sample-level kappa of Engbert–Kliegl rises from 0.34 (no filter) to 0.83 with either filter (Δ = +0.49,
  95% CI [0.37, 0.58] for Savitzky–Golay, [0.40, 0.58] for Kalman+RTS; all 5 held-out recordings improve).
* **At 120 Hz and 60 Hz, essentially no.** Changes are small (|Δkappa| ≤ 0.04, mostly CIs including 0, and slightly negative in a few cases): after
  downsampling, the limit is temporal resolution, not velocity noise.
* **Kalman + RTS is not better than Savitzky–Golay.** Paired differences are within ±0.02 kappa, mostly with CIs that
  include zero (`results/filtering_kalman_minus_savgol.csv`). Both act as a tuned low-pass differentiator.
* Even without added noise, filtering gives a small gain at 500 Hz (Δkappa ≈ +0.03).

These conclusions rest on **5 held-out recordings** — see [Limitations](#limitations).

## Dataset

**Lund2013** (Andersson et al., 2017): 500 Hz SMI recordings with sample-level labels from two expert coders
(MN, RA): fixation, saccade, post-saccadic oscillation (PSO), pursuit, blink, undefined.
Source: <https://github.com/richardandersson/EyeMovementDetectorEvaluation> (data, stimuli and code
are GPL-3.0). The data are **not** redistributed here; `scripts/download_data.py` fetches a pinned commit
into the git-ignored `data/`.

**I use only the 14 image-viewing (static stimulus) recordings** in the "data used in the article" folder
(13 participants; 2 coders each), because fixation/saccade detection is well defined for static scenes,
whereas moving dots and videos contain smooth pursuit that these detectors do not model.
Verified from the dataset documentation and files: columns are timestamp (µs), pupil sizes, gaze x/y in pixels,
label; screen 1024×768 px, 0.38×0.30 m, 0.67 m viewing distance for all files. Details of handling:
blink samples are stored as (0, 0) and treated as missing; one recording (`TH34_img_vy`) has 2 extra trailing
samples in MN's file and is trimmed; the Zemblys (2018) corrected label file replaces MN's `UH29_img_Europe`.

> Andersson, R., Larsson, L., Holmqvist, K., Stridh, M. & Nyström, M. (2017). One algorithm to rule them all? An
> evaluation and discussion of ten eye movement event-detection algorithms. *Behavior Research Methods, 49*,
> 616–637. <https://doi.org/10.3758/s13428-016-0738-9>

## Methods

* **Preprocessing.** Pixels → degrees (Fick angles from the screen geometry), velocity by central difference.
* **Detectors.** *I-VT* (Salvucci & Goldberg, 2000): speed > threshold. *Engbert–Kliegl* (2003): median-based
  noise estimate σ per axis, elliptic threshold λσ, minimum duration 6 ms. EK is also run with its original
  5-point velocity.
* **Velocity estimators for the filtering study.** (a) central difference; (b) Savitzky–Golay derivative
  (order 2/3, window 10–80 ms); (c) constant-velocity Kalman filter + RTS smoother (process noise *q* tuned,
  measurement noise estimated robustly from second differences; NaN gaps skip the update).
* **Evaluation (binary: saccade vs fixation).** Sample-level Cohen's kappa and F1 (saccade, fixation); event-level F1.
  Samples a coder labelled blink, pursuit or undefined are excluded; PSO samples are excluded by default
  (variants where PSO counts as saccade or as fixation are in `results/main_summary.csv`).
  *Event matching:* predicted and true saccade match if temporal IoU ≥ 0.5, one-to-one (greedy by IoU); predicted
  events lying mostly in excluded samples are ignored. Each metric is computed against **each** coder and averaged.
  The **human ceiling** scores coder RA as if it were a detector against MN.
* **Splits.** Train/test by *participant* (never by sample): 9 train / 5 test recordings (fixed seed;
  `results/split.csv`). All parameters are tuned on train (grid search, mean sample-level kappa) and reported on test.
  CIs are 95% bootstrap over test recordings.
* **Filtering study.** Anti-aliased downsampling of 500 Hz to 250, 120, 60 Hz (polyphase FIR), *then* added
  Gaussian noise (0, 0.05, 0.1, 0.2, 0.4° SD, independent per axis; the tracker's own noise is ~0.01–0.02°),
  3 noise repetitions. For every condition, each (detector, estimator) pair is tuned separately on train
  (estimator smoothing parameter *and* detector threshold), so every method has the same tuning budget.

## Results

### Detector comparison (500 Hz, held-out recordings, PSO excluded)

| Detector | Tuned on train | Sample kappa [95% CI] | F1 saccade | F1 fixation | Event F1 [95% CI] |
|---|---|---|---|---|---|
| I-VT | 40 deg/s | 0.82 [0.73, 0.89] | 0.85 | 0.98 | 0.61 [0.41, 0.81] |
| Engbert–Kliegl (central diff.) | λ = 6 | 0.86 [0.80, 0.91] | 0.88 | 0.98 | 0.75 [0.63, 0.87] |
| Engbert–Kliegl (5-point velocity) | λ = 7 | 0.89 [0.84, 0.93] | 0.90 | 0.99 | 0.85 [0.76, 0.94] |
| **Human ceiling (RA vs MN)** | – | 0.95 [0.92, 0.97] | 0.95 | 0.99 | 0.97 [0.96, 0.99] |

![comparison](figures/main_comparison.png)

I-VT's low event F1 (precision ≈ 0.5, recall ≈ 0.9) comes from noise fragmenting and from detecting
post-saccadic tails; it has no minimum duration (see sanity check below). The EK 5-point velocity already
contains smoothing, which previews the filtering result.

### Filtering study

Sample-level kappa (event F1 in parentheses), Engbert–Kliegl detector, held-out recordings
(full tables incl. I-VT and 95% CIs: `results/filtering_summary.csv`):

| Rate | Estimator | noise 0 | 0.1° | 0.2° | 0.4° |
|---|---|---|---|---|---|
| 500 Hz | none | 0.86 (0.75) | 0.78 (0.62) | 0.61 (0.41) | 0.34 (0.14) |
| 500 Hz | Savitzky–Golay | 0.89 (0.86) | 0.88 (0.85) | 0.86 (0.90) | 0.83 (0.86) |
| 500 Hz | Kalman + RTS | 0.89 (0.85) | 0.87 (0.83) | 0.86 (0.85) | 0.83 (0.86) |
| 250 Hz | none | 0.89 (0.89) | 0.86 (0.86) | 0.79 (0.75) | 0.63 (0.50) |
| 250 Hz | Savitzky–Golay | 0.89 (0.89) | 0.87 (0.89) | 0.85 (0.89) | 0.80 (0.83) |
| 250 Hz | Kalman + RTS | 0.88 (0.85) | 0.87 (0.87) | 0.85 (0.88) | 0.80 (0.87) |
| 120 Hz | none | 0.87 (0.90) | 0.86 (0.89) | 0.83 (0.86) | 0.74 (0.76) |
| 120 Hz | Savitzky–Golay | 0.87 (0.90) | 0.86 (0.88) | 0.82 (0.84) | 0.78 (0.78) |
| 120 Hz | Kalman + RTS | 0.85 (0.89) | 0.86 (0.89) | 0.82 (0.86) | 0.78 (0.80) |
| 60 Hz | none | 0.77 (0.80) | 0.77 (0.80) | 0.78 (0.82) | 0.77 (0.79) |
| 60 Hz | Savitzky–Golay | 0.79 (0.84) | 0.80 (0.84) | 0.79 (0.83) | 0.76 (0.79) |
| 60 Hz | Kalman + RTS | 0.79 (0.84) | 0.80 (0.85) | 0.79 (0.83) | 0.74 (0.75) |

![kappa](figures/filtering_kappa.png)
![delta kappa](figures/filtering_delta_kappa.png)

More figures: `figures/filtering_event_f1.png`, `figures/filtering_delta_event_f1.png`, tuning curves and examples.

Reading the results:
1. The unfiltered detectors collapse as noise grows at high rates, because differentiating amplifies noise
   (noise in velocity ≈ σ·fs/√2). Filtering restores most of the performance.
2. At 60 Hz the unfiltered detectors are already flat across noise levels (the velocity noise σ·fs/√2 is small next to
   saccade speeds) but sit at kappa ≈ 0.77–0.80, versus ≈ 0.86–0.89 at ≥ 250 Hz: this is the cost of poor
   temporal resolution (short saccades occupy 1–2 samples) that filtering cannot recover.
3. Savitzky–Golay and Kalman+RTS are indistinguishable at this sample size.

### Sanity check against the literature

`python scripts/sanity_check.py` → `results/sanity_check.txt`, on all 14 recordings:

| Quantity (image stimuli) | Published (Andersson et al., 2017) | This code |
|---|---|---|
| Coder MN / RA saccade count | 376 / 372 | 377 / 374 |
| Coder MN / RA mean saccade duration | 30 / 31 ms | 29 / 31 ms |
| Human–human saccade kappa | 0.95 | 0.95 (PSO excluded), 0.90 (PSO as fixation) |
| I-VT @ 45 °/s saccade kappa | 0.75 | 0.72 (PSO as fixation) / 0.77 (as saccade) / 0.85 (excluded) |
| I-VT @ 45 °/s saccade count (mean duration) | 373 (41 ms) | **1262 (14 ms)** |

The coder statistics match, so the same data/labels are being read correctly; kappa agrees within the ambiguity of
how PSO is scored. The I-VT *event counts differ by ~3×*: this implementation is the raw
threshold rule, while the published IVT evidently post-processes (a minimum duration of ~20 ms gives 297 events of 38 ms
mean, the published-like regime). That fragmentation is why raw I-VT's event-level F1 is low. I did not retune I-VT with a minimum duration;
doing so would likely close much of the gap to EK on event F1. I could not locate published numbers for the
Engbert–Kliegl detector on these data (Andersson et al. evaluated the Engbert–Mergenthaler variant, kappa 0.64), and the pEYES README page reports no numbers for these detectors on this dataset, so I
could not compare to it.

## Reproduce

```bash
conda env create -f environment.yml && conda activate saccade-benchmark
python scripts/download_data.py    # Lund2013 -> data/ (git-ignored)
python scripts/run_benchmark.py    # all CSVs -> results/, figures -> figures/ (fixed seeds, ~1 min)
python scripts/sanity_check.py     # comparison with published numbers
pytest && ruff check . && ruff format --check .
```

## Project structure

```
src/saccade_benchmark/
  io.py          loader for Lund2013 .mat files        preprocess.py  pixels->degrees, velocities
  detectors.py   I-VT, Engbert-Kliegl                  filters.py     Savitzky-Golay, Kalman + RTS
  evaluation.py  kappa, F1, event matching, ceiling    degrade.py     downsampling and noise
  tuning.py      train-split tuning, bootstrap CIs     study.py       the filtering study
  splits.py      split by participant                  synthetic.py   signals with known saccades
scripts/         download_data.py, run_benchmark.py, sanity_check.py
tests/           synthetic-signal tests (no real data needed)
results/ figures/  small outputs, committed       docs/LEARNING.md  plain-language explanations
```

## Limitations

* **Small held-out set:** 5 test recordings from 5 participants (14 recordings in total, one fixed split), so
  CIs are wide, and small differences (e.g. Kalman vs Savitzky–Golay, EK variants) cannot be resolved.
* **Synthetic noise:** noise is i.i.d. Gaussian added *after* downsampling, on top of a clean 500 Hz research tracker.
  Real low-cost trackers have coloured noise, drift, dropouts and jitter that I did not model; the low-rate conditions
  are decimated high-quality data, not real webcam recordings.
* **Ground truth** was labelled at 500 Hz; at lower rates labels are taken from the nearest 500 Hz sample, so
  very short saccades may be single samples or lost.
* **Binary scoring:** PSO, pursuit, blink and undefined samples are excluded, so numbers are not directly
  comparable to multi-class results in the literature (PSO handling alone moves I-VT kappa between 0.72 and 0.85).
  Recording `TH34_img_vy` has coder RA labelling 658 samples as pursuit in a static-image trial.
* **Detectors are plain:** no post-processing for I-VT; EK's minimum duration is fixed at 6 ms. Only tuning
  on sample-level kappa; no noise-adaptive I-VT.
* Kalman uses a constant-velocity model with constant *q*; adaptive/saccade-aware models might do better.
* Image data only; no fixation-duration analysis, no smooth pursuit.

## License and author

Code: MIT (see `LICENSE`). Lund2013 data: GPL-3.0, © its authors; not included in this repository.

Author: Ramandeep Dewan (Integrated M.Sc. Physics, SVNIT).
