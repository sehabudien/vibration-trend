# Vibration Trend Classification and Onset Estimation

[![make.fun · u-quick-pika-95-7579-vibration-trend-classification-8b5c2a08](https://make.fun/badge/u-quick-pika-95-7579-vibration-trend-classification-8b5c2a08.svg)](https://make.fun/bounty/u-quick-pika-95-7579-vibration-trend-classification-8b5c2a08?utm_source=github&utm_medium=readme&utm_campaign=u-quick-pika-95-7579-vibration-trend-classification-8b5c2a08)
[![rank](https://make.fun/badge/u-quick-pika-95-7579-vibration-trend-classification-8b5c2a08/sehabudien/vibration-trend/rank.svg)](https://make.fun/bounty/u-quick-pika-95-7579-vibration-trend-classification-8b5c2a08/leaderboard?utm_source=github&utm_medium=readme&utm_campaign=u-quick-pika-95-7579-vibration-trend-classification-8b5c2a08)
[![reward](https://make.fun/badge/u-quick-pika-95-7579-vibration-trend-classification-8b5c2a08/sehabudien/vibration-trend/reward.svg)](https://make.fun/bounty/u-quick-pika-95-7579-vibration-trend-classification-8b5c2a08?utm_source=github&utm_medium=readme&utm_campaign=u-quick-pika-95-7579-vibration-trend-classification-8b5c2a08)

A vibration-series classifier for a $20 bounty on [make.fun](https://make.fun/bounty/u-quick-pika-95-7579-vibration-trend-classification-8b5c2a08).

`main.py` (Python 3.13, standard library only) reads a UTF-8 JSON line from
a `.in` file in `MAKEFUN_INPUT_DIR` (default `/input`) and writes a UTF-8
JSON line to the matching `.out` file in `MAKEFUN_OUTPUT_DIR` (default
`/output`). Each case is classified as `sustained_rise`, `step_stable`,
`spike_recovery`, `no_change` or `insufficient_data`, with `onset_time`
(the day the baseline change began) or `null`.

## How it works

1. **Floor detection** — inactive periods log near-zero "floor" readings.
   The largest multiplicative gap in the sorted values (gap > 5×, lower
   cluster < 60% of readings, lower max < 0.3× the upper median) marks the
   floor; those readings are excluded from level work but kept as
   timestamps for the span rules.
2. **De-glitching** — a median filter (window 3) kills isolated sensor
   glitches; the smoothed series is summarised into ~50 equal-count time
   bins, and the noise scale σ is the MAD of the bin first-differences.
3. **Spike test first** — the binned peak must exceed the pre-peak median
   by more than max(5σ, 0.4×pre), a contiguous run of smoothed readings
   above pre + 0.25×elevation must cover ≥ 3 readings and ≥ 2 days, and
   the series must recover toward the pre level afterwards.
4. **Level-change split scan** — the split with the largest relative level
   shift among splits with t-score > 4, with an autocorrelation-aware
   significance adjustment. A shift only counts if it exceeds 1.5× the IQR
   of the pre-split bins (correlated-noise wander revisits its own levels)
   and is at least 15% of the pre level.
5. **Rise vs step** — Theil–Sen slope over the post-split bins, the
   late/early post ratio, and a model comparison (flat-then-linear SSE vs
   two-level SSE on the bins).
6. **Onset** — steps use an adaptive-fraction threshold crossing (midpoint
   when the step is noisy relative to its height, early crossing when it is
   clean); spikes use a low-threshold crossing at the start of the
   elevation; rises use the mean of an L1 flat-then-linear kink fit +
   small-threshold crossing and a back-extrapolation of a line fitted to
   the early clearly-rising portion. All crossings are interpolated
   between adjacent readings.
7. **Confirmation validation** — a change needs ≥ 15 active readings
   spanning ≥ 14 days, ≥ 6 readings spanning ≥ 10 days before the onset,
   and ≥ 7 readings spanning ≥ 14 days at/after the onset (rules A/B/C and
   the brief's confirmation rules); otherwise `insufficient_data`.

## Verification

Public examples (dev phase): **8/8 labels correct, 4/4 change onsets
within the checker's ±4-day bracket**. A synthetic suite of 18 series
(linear / accelerating / slow / two-stage rises, abrupt / small / ramp /
overshoot / gap steps, 3-day / 7-day / partial spikes, flat / drift /
cyclic / heavy-AR-noise no-change) scores **18/18 labels**; the only misses
are onset estimates on the two most extreme synthetic rise shapes
(pure quadratic and square-root), which are harsher than the public
examples. Each case runs in well under the 1.2 s cap.
