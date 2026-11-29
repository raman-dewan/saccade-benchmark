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
