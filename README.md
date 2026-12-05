# Vibration Trend Classification and Onset Estimation

![Competition](https://make.fun/badge/u-quick-pika-95-7579-vibration-trend-classification-8b5c2a08.svg)
![Rank](https://make.fun/badge/u-quick-pika-95-7579-vibration-trend-classification-8b5c2a08/diboyy/u-quick-pika-95-7579-vibration-trend-classification-8b5c2a08-entry-v3/rank.svg)
![Reward](https://make.fun/badge/u-quick-pika-95-7579-vibration-trend-classification-8b5c2a08/diboyy/u-quick-pika-95-7579-vibration-trend-classification-8b5c2a08-entry-v3/reward.svg)

[Vibration Trend Classification and Onset Estimation on make.fun](https://make.fun/bounty/u-quick-pika-95-7579-vibration-trend-classification-8b5c2a08)

Read an irregularly sampled vibration series. Identify its underlying trend and
estimate the start of any lasting or temporary change.

## Solver

`main.py` (Python 3.13, standard library only) reads one JSON line
(`timestamps`, `values`) from `MAKEFUN_INPUT_DIR` and writes
`{"label", "onset_time"}` to `MAKEFUN_OUTPUT_DIR`.

- Works in log10 space on active readings only: a floor split via the largest
  log gap separates low inactive floor readings from the active regime.
- Rules A/B for `insufficient_data` (fewer than 15 active readings, or an
  active span under 14 days); glitches replaced by neighbour medians.
- Binned medians + smoothed levels, then weighted least-squares segment fits
  (1-split step, kink rise, 2-split spike) with confirmation gates, and an
  onset refinement with a slope-aware walk-back.
- Labels: `sustained_rise`, `step_stable`, `spike_recovery`, `no_change`,
  `insufficient_data`. Deterministic; max ~0.10 s per case (cap 1.2 s).

Dev verification: 8/8 examples pass (labels all correct, onsets within
tolerance).
