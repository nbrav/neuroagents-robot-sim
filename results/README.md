# Tracking results

## Detailed-arm feedback delays

See the [experiment guide](../docs/delay_study.md) for the protocol and replay commands.

- [Study results](reference/delays/results.md) summarize the 12 test delays.
- [Summary](reference/delays/summary.csv) contains means and sample deviations.
- [Per-seed scores](reference/delays/by_seed.csv) link to the [checkpoint list](reference/delays/checkpoints.csv).
- [PD sweep](reference/delays/pd_sweep.csv) contains 61 delays from 0–500 ms.
- `reference/delays/study.zip` holds the weights, histories, original trial metrics
  and contact replays used by `python -m experiments.delays report`.

## Hardware protocol matrix

[`reference/replica_candidate_summary.json`](reference/replica_candidate_summary.json)
records one simulated cycle per condition on the two-axis assembly. It provides
a regression check for the default PD controller. Hardware validation is pending.

```bash
python run_replica.py --headless --csv results/runs/trial.csv
python run_suite.py --output results/runs/matrix
```

Single runs save CSV plus `.metadata.json`, `.statistics.json` and `.model.xml`.
The matrix saves per-trial raw CSV/metadata, per-condition model/statistics,
`protocol.json`, and summary CSV/JSON. Use a new or empty matrix output directory.
All output is synthetic; `hardware_validated` remains false.

First four CSV columns: `ideal_x`, `ideal_y`, `real_x`, `real_y`, all in angular
notebook coordinates (degrees), not Cartesian XY. `real` is motor encoder angle
divided by gear ratio. Gyro angles are integrated body-axis observations;
`gyro_speed_x/y` remain the notebook's zero placeholders, while
`sim_gyro_rate_x/y_deg_s` hold actual simulated rates. Additional columns record
nominal time/phase, profiled motor reference, encoder motor angle, true joint
angle, motor-shaft requested/applied torque, tool XYZ and contact count.
Suite raw logs add `series_id`, one per repetition within each condition.

Statistics, independently for X and Y:

| Field | Meaning |
| --- | --- |
| `rmse_deg` | Square root of mean squared actual-minus-ideal angular error |
| `rmse_lowest_error_95pct_deg` | RMSE on errors at/below the per-axis 95th percentile of absolute error; NOT a confidence interval |
| `max_abs_error_deg` | Maximum absolute error |
| `mean_lag_steps` / `mean_lag_ms` | Mean full-correlation maximizing shift across valid series, before rounding |
| `rounded_mean_lag_steps` / `rounded_mean_lag_ms` | Rounded sample-shift mean and its time conversion, matching the supplied integer-lag recipe |

Undefined constant-signal lag is JSON null / blank CSV. Positive lag means actual
follows ideal. Periodic signals can yield ambiguous lag peaks. RMSE is never
improved by shifting signals in time. Timing is nominal command/logging time,
not measured hardware I/O latency. Five cycles are one series by default; repeated
runs create separate series. Identical deterministic repetitions do not establish
statistical confidence.

Each metadata record contains the resolved configuration, seed, geometry and model
hashes and run counts. `.model.xml` is the exact compiled-plant input. Geometry
and control assumptions are documented in [the current setup](../docs/robot_setup.md).
