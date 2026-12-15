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
joint angles. The default run uses five clockwise cycles at a 45 ms command
interval. Use `--no-hud` to hide the information panel.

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

| Viewer command | Target speed | Time per loop at 45 ms |
| --- | ---: | ---: |
| `mjpython run_replica.py --phase-step-deg 1` | 0.25× | 16.2 s |
| `mjpython run_replica.py --phase-step-deg 2` | 0.5× | 8.1 s |
| `mjpython run_replica.py --phase-step-deg 4` | 1× (default) | 4.05 s |
| `mjpython run_replica.py --phase-step-deg 8` | 2× | 2.025 s |

One loop covers 360° of trajectory phase. The times above use the default
45 ms command interval. Changing `--sample-period-ms` also changes the loop
time. Keep it fixed when comparing phase steps. Add `--cycles 1` to any
command for a single loop.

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
| `results/` | Metric definitions and a synthetic one-cycle reference for each condition |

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
