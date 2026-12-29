# 🤖🧠 NeuroAgents Robot Simulation

Simulate a two-axis LEGO arm in MuJoCo and compare how controllers track a
figure-eight trajectory. The arm rotates at the base and lifts at the upper hinge.
The default controller uses motor-angle PD. An optional recurrent controller
can be trained on the same model.

![Two-axis arm at its neutral pose in MuJoCo](docs/images/replica_preview.png)

The lower assembly uses **125 mm and 95 g**, and the upper boom uses **220 mm
and 75 g**. The frame, hinge placement and tool offset are approximations based
on video. Drive parameters and mass distribution still need hardware validation.
See the [model assumptions](docs/robot_setup.md) and
[verification worksheet](docs/robot_verification.md).

[View delay study results](results/reference/delays/results.md) ·
[Replay a trained RNN](#compare-controllers-with-delayed-feedback) ·
[Reproduce the experiments](docs/delay_study.md)

## Install

From the repository root, create a Python 3.11 environment. If your Python 3
executable is named `python`, use that command in place of `python3`.

```bash
python3 -m venv .venv
```

Activate the environment using your shell's activation command, such as
`source .venv/bin/activate` in Bash or Zsh, or `.venv\Scripts\Activate.ps1`
in PowerShell. Install the simulation dependencies in that environment.

```bash
python -m pip install -r requirements.txt
```

## Run the arm

Run `python run_replica.py` in the activated environment to open the viewer.
If the viewer requires MuJoCo's dedicated launcher, run this instead.

```bash
mjpython run_replica.py
```

The orange line shows the commanded tool path, yellow marks the current target,
and blue traces actual motion. The simulator derives these positions from
joint angles. The default run traces five clockwise figure-eights. Each takes
**5.4 seconds** at 4° of phase per 60 ms command interval. Both motors use
**Kp = 0.18** and **Kd = 0.012** in motor coordinates. Feedback delay defaults
to zero. Use `--no-hud` to hide the information panel.

For a quick run without a window, or to save a different condition, use the
following commands inside the activated environment.

```bash
python run_replica.py --headless --cycles 1
python run_replica.py --describe
python run_replica.py --headless --preset 40_15_step2 --sample-period-ms 30 --direction CCW --csv results/runs/trial.csv --plot results/runs/trial.svg
```

The CSV command also saves statistics, metadata and the generated robot XML.
Reusing an output filename overwrites that run.

## Change the target speed

Use `--phase-step-deg` to set how far the yellow target advances around the
figure-eight on each command. Start at 1° and increase the step to see how
closely the blue trace follows the orange path. This leaves the motor limits
and PD gains unchanged.

| Viewer command | Target speed | Time per loop at 60 ms |
| --- | ---: | ---: |
| `mjpython run_replica.py --phase-step-deg 1` | 0.25× | 21.6 s |
| `mjpython run_replica.py --phase-step-deg 2` | 0.5× | 10.8 s |
| `mjpython run_replica.py --phase-step-deg 4` | 1× (default) | 5.4 s |
| `mjpython run_replica.py --phase-step-deg 8` | 2× | 2.7 s |

One loop covers 360° of trajectory phase. The times above use the default
60 ms command interval. Changing `--sample-period-ms` also changes the loop
time. Keep it fixed when comparing phase steps. Add `--cycles 1` to any
command for a single loop.

## Test feedback delay and command intervals

The command interval sets how often the yellow target advances and the simulator
logs a sample. Feedback delay sets the age of the encoder position and velocity
the controller receives. With a 30 ms delay, a control update at 100 ms uses
measurements from 70 ms. PD and physics still run every 1 ms. The default
feedback delay is zero. The viewer shows both timing settings.

Compare fresh feedback with a 60 ms delay using the detailed replica and PD.

```bash
mjpython run_replica.py --preset 40_15_step2 --sample-period-ms 45 --feedback-delay-ms 0 --loop-period-ms 5400 --cycles 1
mjpython run_replica.py --preset 40_15_step2 --sample-period-ms 45 --feedback-delay-ms 60 --loop-period-ms 5400 --cycles 1
```

To isolate the effect of velocity feedback on PD damping, try these three
runs with the same default trajectory, gains and 60 ms command interval.

```bash
# A. Current position and velocity
mjpython run_replica.py --feedback-delay-ms 0 --cycles 1

# B. Position and velocity both delayed by 60 ms
mjpython run_replica.py --feedback-delay-ms 60 --cycles 1

# C. Position delayed by 60 ms with current velocity for local damping
mjpython run_replica.py --feedback-delay-ms 60 --local-velocity --cycles 1
```

The third case assumes current motor speed is available locally. The viewer
shows position and velocity delays separately. All three cases use the same
motor torque limits.

To compare 12 timing combinations without opening the viewer, choose a new
or empty output folder and run the following command.

```bash
python3 run_suite.py --preset 40_15_step2 --direction CW --cycles 1 --sample-periods-ms 30 45 60 --feedback-delays-ms 0 30 45 60 --loop-period-ms 5400 --output results/runs/timing
```

The 5.4 s loop keeps the average target speed fixed. It overrides the preset's
phase step with 2°, 3° and 4° at 30, 45 and 60 ms respectively. Choose a loop
duration that gives a whole number of commands and an integer phase step.
Omit `--loop-period-ms` to keep the preset's step and let target speed change.

In `summary.csv`, compare `x_physics_rmse_deg` (base) and `y_physics_rmse_deg`
(arm). The sweep scores every physics step, excluding the extra final hold
when a loop duration is specified. `torque_limited_pct` counts the percentage
of those steps where either motor request exceeded its limit. The viewer and
regular `x_rmse_deg` and `y_rmse_deg` use samples taken at each command.
Both scores compare the target with the current encoder measurement. Only
the controller receives the delayed measurement.

## Run all 18 conditions

| Preset | Base range label | Arm range label | Phase step | Base / arm speed |
| --- | ---: | ---: | ---: | ---: |
| `60_20_step4` | ±60° | ±20° | 4° | 180 / 80 °/s |
| `40_15_step2` | ±40° | ±15° | 2° | 100 / 80 °/s |
| `30_10_step2` | ±30° | ±10° | 2° | 100 / 80 °/s |

Each preset runs clockwise and counterclockwise at **30, 45 and 60 ms**.
Choose a new or empty directory for each suite.

```bash
# Five cycles per condition
python run_suite.py --output results/runs/matrix

# One cycle per condition
python run_suite.py --cycles 1 --output results/runs/smoke

# Three trials per condition with separate series IDs and seeds
python run_suite.py --repeats 3 --output results/runs/repeated
```

Each suite writes raw trial logs, per-condition statistics, the resolved
configuration and model, and summaries in CSV and JSON. The default run has
zero sensor noise, so repeated trials give identical results.

## Compare controllers with delayed feedback

### BPTT and E-prop on the detailed replica

The [paired learning study](docs/credit_assignment.md) compares two ways to
train the same recurrent controller across 12 feedback delays and five seeds.
With a separate network for each delay, mean tool-path RMSE was 58.6 mm for
BPTT and 84.4 mm for rate-based E-prop. [View all six figures](results/reference/credit/comparison.pdf).

Restore the trained networks and rebuild the comparison from saved trials with

```bash
python -m pip install -r requirements-training.txt
python -m experiments.credit report
```

### Detailed replica

The [delay study](docs/delay_study.md) compares PD with fixed, randomized
and matched training delays across five seeds. [View the tables](results/reference/delays/results.md)
or [inspect all six metrics](results/reference/delays/six_metrics.png).

From an activated environment, restore the saved models and regenerate the
plots. Then replay the random-delay network at 100 ms.

```bash
python -m pip install -r requirements-training.txt
python -m experiments.delays report
python run_replica.py --controller rnn --checkpoint results/runs/delays_report/models/s7/random/best.pt --feedback-delay-ms 100 --headless
```

For the viewer, remove `--headless` and use `mjpython` if required. The report
command needs no compiler or retraining. It writes to `results/runs/delays_report/`.
For subsequent reports, choose a fresh `--output` directory. To train from scratch
or repeat the PD sweep, follow the [experiment commands](docs/delay_study.md#run-new-experiments).

### Simplified arm

The separate `run_2dof_delay_experiments.py` benchmark uses the simplified arm
in `configs/arm_2dof.json` and a Lissajous trajectory. It compares PD, BPTT-RNN,
SHAC and two RTRRL modes (frozen and online). Its feedback delays of 0, 30, 45
and 60 ms are independent of the command interval. This benchmark requires
`requirements-training.txt`. Run `python run_2dof_delay_experiments.py --help`
for options. The speed examples above use the detailed replica.

## How tracking works

- The PD controller computes `Kp × (reference − encoder angle) − Kd × encoder velocity`
  in motor coordinates. It limits reference speed, acceleration and applied
  torque. It has no integral term or gravity compensation.
- Physics and PD update every 1 ms. The selected interval controls new angle
  commands and logging. It does not add sensor delay.
- The hardware notebook interprets the step as a phase increment. Its figure-eight
  formula gives arm peaks near 14.14°, 10.61° and 7.07° for the three presets.
  Set `trajectory.angle_convention` to `actual_amplitudes` to test full arm amplitudes.
- Speeds default to motor-shaft degrees per second. Use `--speed-basis joint` to
  test joint speeds with the assumed 3:1 gearing.
- [Tracking metrics](results/README.md) include RMSE, trimmed RMSE, maximum
  absolute error and cross-correlation lag. Trimming the largest 5% of errors
  does not produce a confidence interval.

## Project files

| Path | Contents |
| --- | --- |
| `run_replica.py` / `run_suite.py` | Single run and full test matrix |
| `configs/replica_candidate.json` | Geometry, drives, sensor settings and presets |
| `robot_models/replica.xml` / `robot_models/replica.py` | Assembly template and model builder |
| `controllers/` | PD, BPTT-RNN, SHAC and RTRRL motor controllers |
| `scenarios/` | Figure-eight trajectory and preset selection |
| `simulation/` | Physics loop, measurements, viewer, plots and statistics |
| `training/`, `train_rnn.py`, `compare_controllers.py` | Optional RNN training and paired comparisons |
| `reference/hardware_protocol.ipynb` | Hardware notebook used to define the trajectory |
| `checks/` | Simulation, metric and training checks, plus preview rendering |
| `docs/` | Robot assumptions, calibration worksheet and training guide |
| `experiments/credit/` | Paired BPTT and rate E-prop training, evaluation, profiling and figures |
| `experiments/delays/` | Detailed-arm delay sweep, multi-seed training, testing and plots |
| `results/reference/` | One-cycle PD baseline, study tables, plots and selected checkpoints |
| `results/runs/` | Local generated outputs excluded from Git |

## Verify the simulation

```bash
python -m checks.check_replica
python -m checks.check_suite
```

These checks cover trajectory timing, motor gearing, seeded sensor readings,
arm geometry, masses, all 18 conditions and tracking statistics. They verify
simulation behavior. Physical accuracy requires separate hardware measurements.

For optional neural controller training, see the
[RNN training guide](docs/rnn_bptt.md). Checkpoints must match the robot
geometry, drive configuration and physics timestep.
