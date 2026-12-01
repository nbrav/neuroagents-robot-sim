# Replica experiment results

Store generated outputs under `runs/` (ignored by Git):

```bash
python run_replica.py --headless --csv results/runs/replica.csv \
  --plot results/runs/replica.svg
```

This creates a CSV, an SVG plot, a `.metadata.json` snapshot and a `.model.xml`
containing the exact generated two-motor plant. Outputs are synthetic, not physical
robot recordings. File paths supplied to the CLI replace existing files.

| CSV columns | Meaning / units |
| --- | --- |
| ideal_x, ideal_y | Commanded angular targets in notebook coordinates, degrees |
| real_x, real_y | Encoder motor angles divided by positive gear ratio, degrees |
| gyro_angle_x, gyro_angle_y | Integrated simulated gyro angles, degrees |
| gyro_speed_x, gyro_speed_y | Zero placeholders retained from source notebook; not measured speeds |
| time_s, phase_deg | Nominal command timestamp and trajectory phase |
| reference_motor_x_deg, reference_motor_y_deg | Speed/acceleration-limited motor references |
| encoder_motor_x_deg, encoder_motor_y_deg | Motor-side encoder observations |
| true_joint_x_deg, true_joint_y_deg | Physical joint angles used only for evaluation |
| applied_motor_torque_x_Nm, applied_motor_torque_y_Nm | Clipped motor-shaft torques |
| requested_motor_torque_x_Nm, requested_motor_torque_y_Nm | Unclipped PD requests |
| sim_gyro_rate_x_deg_s, sim_gyro_rate_y_deg_s | Simulated rates, distinct from placeholder columns |
| tool_x_m, tool_y_m, tool_z_m | Actual tool position; no Cartesian target is specified |
| contacts | Number of active simulated contacts at the command sample |

The metadata records the resolved configuration, versions, seed, file/model hashes,
run counts and `hardware_validated: false`. Contact counts in metadata cover all
physics steps, not only the sampled CSV rows. Timestamps are nominal simulation
time; the hardware notebook's wait also has execution/I/O overhead.

`reference/replica_candidate_summary.json` is a compact synthetic regression
baseline for the default configuration. It is not an accuracy requirement or a
hardware measurement. Substantial lag with placeholder PD gains is expected.
When configuration/calibration changes, regenerate and explain the reference
rather than interpreting a different score as a controller improvement.

See [the experiment guide](../docs/replica_experiment.md) for assumptions and
[the hardware worksheet](../docs/robot_verification.md) for pending confirmations.


## Recurrent-controller trials

`train_rnn.py` saves checkpoints, settings, training/validation histories and paired
PD/RNN evaluations inside its ignored run directory. `summary.json` separates
training-speed replays, held-out speed tests and initialization ablations. The
metrics score all physics steps against current commands, not just CSV samples.
See [the BPTT guide](../docs/rnn_bptt.md) for the exact comparison contract.
`reference/rnn_bptt_trial.json` records the first exploratory simulation trial; it
is neither a hardware result nor evidence of general superiority over PD.


## Controlled speed sweeps

`compare_controllers.py` produces `protocol.json`, per-direction `cases.json`,
pooled `summary.csv` / `.json`, `report.md`, PNG/SVG charts and command-sampled
`raw/` logs. Full and steady scores are computed at every physics step. Steady
scoring excludes one complete initial cycle and includes the protocol's final
endpoint hold. Direction-pooled RMS is computed from pooled squared errors, not
an arithmetic average of the two RMS values. Correlation lag is diagnostic only;
no time shift is applied to the primary tracking score.

Actual motor torque >=98% of its limit is recorded as near-limit use, so RNN
tanh outputs and clipped PD outputs are assessed consistently. Identical seed
repetitions are not treated as independent samples in this deterministic setting.
