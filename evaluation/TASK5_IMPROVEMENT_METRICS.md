# Task 5 redesign-improvement metrics

Task 5 is evaluated in two stages on the same fixed 100-case panel.

- Stage A scores the binary `needs_improvement` decision on all 100 cases.
- Stage B evaluates a proposed redesign only when both the ground truth and
  the model decision are positive. Each such redesign is independently solved
  with ADS Momentum and paired with the original response for the same case.

The primary per-design specification error is the mean absolute dB error over
all requested S11, S12, S21, and S22 values in `spec.sample_points`. This is
the same all-S landmark convention used by the Task 4 evaluator.

```text
delta_specification_error_db
  = original_specification_error_db
  - improved_specification_error_db
```

A positive delta is better. `improvement_success` is one exactly when this
delta is positive.

The summary reports multiple denominators so that solver failures are not
hidden:

- `improvement_success_rate_evaluable`: successes divided by successful
  paired ADS simulations.
- `improvement_success_rate_true_positive_candidates`: successes divided by
  Stage A true-positive redesign candidates; failed simulations count as
  unsuccessful.
- `end_to_end_improvement_success_rate_gt_positive`: successes divided by all
  64 ground-truth-positive cases.
- `end_to_end_improvement_success_rate_all_100`: successes divided by all 100
  panel cases.

The mean and median error deltas are both reported. The mean measures aggregate
error reduction but is sensitive to a few severe degradations; the median and
the design-level success rate expose whether the typical redesign improved.
Secondary diagnostics include S21-only error, per-landmark-value improvement,
strict target attainment at 1, 2, and 3 dB, passivity, and reciprocity.

Files:

- `rfbench_eval/task5_improvement.py` implements the paired all-S landmark
  error and positive-is-better delta calculations for frequency-aligned
  magnitude sweeps.

The proprietary ADS projects and raw solver stores are not redistributed.
