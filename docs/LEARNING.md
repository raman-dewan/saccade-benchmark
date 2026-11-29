# Learning notes

Plain-language notes on what each milestone builds and why. Written so you can explain it in an interview.

## v0.1.0 — data loader, I-VT, evaluation

**The data.** Lund2013: people looked at pictures while an SMI tracker recorded gaze 500 times per second.
Two experts (MN, RA) labelled *every sample* as fixation, saccade, PSO, pursuit, blink or undefined. Those
labels are the "ground truth" (really: the human gold standard — humans disagree a little, and that is
measured too).

**Pixels to degrees.** Eye-tracking papers quote speed in degrees of visual angle per second, because that
is what the eye does regardless of screen size. We know the screen size (0.38 x 0.30 m), pixels (1024 x 768)
and viewing distance (0.67 m), so a pixel offset becomes an angle with trigonometry (`atan`).

**Velocity by central difference.** Speed at sample *i* is (position[i+1] - position[i-1]) divided by the
time between them. It is the simplest velocity estimate, but differentiating amplifies noise.

**I-VT (velocity threshold).** If gaze speed > threshold, call the sample a saccade, else fixation. Simple
and fast, but the right threshold depends on noise level, so we *tune it on training recordings*.

**Cohen's kappa.** Raw accuracy is misleading when 90% of samples are fixations (always saying "fixation"
gets 90%). Kappa = (observed agreement - agreement expected by chance) / (1 - chance agreement). 0 is
chance, 1 is perfect.

**F1.** Harmonic mean of precision (of the saccades I flagged, how many are real) and recall (of the real
saccades, how many I found). Event-level F1 counts whole saccades, matched when their time overlap
(intersection over union) is at least 0.5.

**Train/test split by participant.** Samples from one recording are strongly correlated, so splitting by
sample leaks information. We tune on some participants and report on others.

**Human ceiling.** Two experts do not agree perfectly; their agreement is the best any algorithm can
reasonably be expected to reach.

### Interview questions
1. *Why use kappa rather than accuracy for saccade detection?* Class imbalance: most samples are fixations,
   so accuracy rewards doing nothing. Kappa corrects for chance agreement.
2. *Why split by recording/participant instead of by sample?* Neighbouring samples are nearly identical, so a
   sample-level split lets the model see the test data; scores would be optimistic.
3. *Why does I-VT produce many false saccades on noisy data?* Differentiation amplifies noise, so noise
   spikes cross the threshold; raising the threshold then misses small saccades. This tradeoff is what
   filtering is meant to ease.

## v0.2.0 — Engbert–Kliegl adaptive threshold

**Problem with a fixed threshold.** A noisy recording has higher baseline speed everywhere, so a threshold
that works for a clean one fires constantly on noise (see the synthetic test where 4x noise makes I-VT
precision collapse).

**Engbert & Kliegl (2003).** Estimate the noise *from the recording itself*: sigma = sqrt(median(v²) − median(v)²)
per axis. The median is barely influenced by saccades because they are only ~5% of samples. Then flag a
sample when (vx/(λσx))² + (vy/(λσy))² > 1 — an *ellipse* in (vx, vy) space instead of a circle, since
horizontal and vertical noise differ. λ is a multiplier (tuned: 6, matching the paper's choice), and a minimum
duration (6 ms = 3 samples) removes one-sample spikes. For Gaussian noise this sigma is ≈ 0.67 × the standard
deviation, so λ = 6 is roughly a 4-SD threshold.

**Two velocity estimates.** Central difference uses 2 neighbours; E&K's original 5-point formula averages two
central differences, i.e. a built-in smoothing step. That it scores higher (kappa 0.89 vs 0.86) previews the
filtering study: *smoothing the velocity before thresholding helps*.

**Bootstrap CIs.** With only 5 test recordings, we resample recordings (2000 times) to show how uncertain each
mean is. The intervals are wide and overlap for neighbouring detectors — differences between EK variants are
suggestive, not proven.

### Interview questions
1. *Why use the median instead of the standard deviation for noise?* Saccade samples are huge outliers that
   inflate the SD (and so the threshold); the median ignores them.
2. *What does λ trade off?* Small λ catches small saccades but also noise; large λ is clean but misses small
   saccades. It is tuned on training data.
3. *Why is the threshold an ellipse?* Noise differs on the x and y axes, so each axis is normalised by its own
   sigma before combining.

## v0.3.0 — the filtering study (Savitzky–Golay vs Kalman + RTS)

**Why filter?** Velocity is a derivative, and derivatives amplify noise (at 500 Hz, noise of 0.4° SD becomes
~140°/s of velocity noise — comparable to a small saccade). Smoothing before differentiating trades a little
blurring of saccade edges for much less noise.

**Savitzky–Golay.** Slide a window over the signal, fit a low-order polynomial (order 2–3) by least squares,
and read the derivative of that polynomial at the window centre. One call to `scipy.signal.savgol_filter(deriv=1)`.
With a 3-sample window and order 2 it is exactly the central difference — so "no smoothing" is inside the search space.

**Kalman filter + RTS smoother.** Model the eye as moving at (nearly) constant velocity: state = [position, velocity];
each step, velocity may change by random "acceleration noise" (strength *q*); we observe position with noise
variance *r*. The Kalman filter alternates *predict* and *update* using the Kalman gain, which weighs the model
against the measurement. The RTS smoother then runs backwards so every estimate also uses *future* samples (offline
only, which is fine here). Large *q* = trust the data (follows saccades), small *q* = trust the model (smooth).
Missing samples (blinks) just skip the update step, so the model bridges the gap.

**Fair comparison.** Every method gets the same tuning budget: smoothing parameter and detector threshold are
chosen on training recordings *separately for every noise level and sampling rate*, then scored on held-out
recordings. Otherwise, "filtered" would win simply because it had more knobs tuned.

**Degradation.** Downsampling uses an anti-aliasing low-pass (polyphase FIR) first — without it, fast components
fold back ("alias") into the low-rate signal. Noise is added *after* downsampling, i.e. at the target tracker's own rate.

**What we found (see README for the numbers).** At 500/250 Hz, filtering rescues detection when noise is high
(Δkappa up to ~+0.5); at 120 and 60 Hz it barely helps, because there is little noise relative to the saccade
signal after decimation and temporal resolution is the bottleneck. Kalman+RTS and Savitzky–Golay were statistically indistinguishable:
differences ≤ ~0.02 kappa with CIs spanning zero. That is expected — both are, at heart, tuned low-pass differentiators.

### Interview questions
1. *Why use an RTS smoother rather than just a Kalman filter?* The filter only uses past samples and lags behind
   saccade onsets; the smoother also uses future samples. Offline analysis can afford that.
2. *Why downsample with an anti-aliasing filter?* Without it, energy above the new Nyquist frequency aliases into
   the signal and creates fake velocity content; real low-rate trackers have analog/optical low-pass behaviour.
3. *Why tune the filter separately per noise condition?* The best smoothing strength depends on the noise level;
   a fixed filter would be over-smoothing in clean data and under-smoothing in noisy data, biasing the comparison.

## v1.0.0 — validation and what the numbers mean

**Sanity checks.** Before trusting results, compare with something known. Here the two coders' saccade counts
and durations (377/374, 29/31 ms) match the paper (376/372, 30/31 ms), and human–human kappa is 0.95 in both — so
the data are read correctly. I-VT kappa (0.72–0.85 depending on PSO handling) brackets the published 0.75.
The one *mismatch* (3× more I-VT events than the paper) was investigated rather than ignored: raw thresholding
fragments events because noise crosses the threshold for 1–3 samples; a minimum duration removes this.

**PSO (post-saccadic oscillation).** The eye wobbles briefly after a saccade; humans label it separately. A
velocity detector either calls it saccade or fixation. Scoring choices like this change kappa by ~0.1, which is
why we report the variants and why comparing numbers across papers needs care.

**Honest statistics.** 5 test recordings means wide bootstrap CIs. "Kalman is not better than Savitzky–Golay" really
means "no difference detectable with this data", not "proven equal".

**Findings to say out loud.** Filtering matters when sampling is high and noise is high (Δkappa up to +0.5 at 500 Hz,
0.4° noise); at ≤120 Hz the limit is temporal resolution; Kalman ≈ Savitzky–Golay.

### Interview questions
1. *Your Kalman filter didn't beat Savitzky–Golay. Why not?* Both are linear low-pass differentiators; with a
   constant-velocity model and tuned q, the Kalman/RTS smoother has an effective impulse response similar to a
   polynomial smoother. Advantages would show with missing data, adaptive q, or non-uniform sampling.
2. *Why doesn't filtering help at 60 Hz?* Velocity noise scales with sampling rate (σ·fs/√2), so it is already small;
   the remaining errors come from saccades lasting only 1–2 samples, which no filter can resolve.
3. *How did you validate the pipeline?* Synthetic signals with known saccades in unit tests; comparison of coder
   statistics and I-VT kappa to the published paper; inspection of figures; fixed seeds and a from-scratch rebuild.
