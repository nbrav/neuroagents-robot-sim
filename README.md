# Robot replica simulation

A MuJoCo simulation of a two-motor experiment on a Mr Jos six-axis LEGO-style
robot arm. This is the robot platform for the project: establish a hardware-matched
plant and a plain PD baseline first, then develop and compare recurrent controllers.

**Current status:** the experiment is runnable and tested, but the drive mapping,
PD gains, home pose and physical parameters still need hardware confirmation.
The simulator is not yet a validated digital replica of the assembled robot.

## Setup

Use Python 3.11 in an isolated environment. From the repository root:

```bash
python -m venv .venv
```

Activate that environment using your shell's activation command, then install:

```bash
python -m pip install -r requirements.txt
```

The pinned dependencies are MuJoCo 3.17.0 and NumPy 1.26.1. Headless runs need no
window; the interactive viewer needs a graphical environment.

## Run the replica

```bash
# Inspect the current robot configuration and outstanding assumptions.
python run_replica.py --describe

# Watch the robot with the commanded path, moving target and actual tool trace.
python run_replica.py

# Record the full five-cycle protocol and an angular-tracking plot.
python run_replica.py --headless --csv results/runs/replica.csv \
  --plot results/runs/replica.svg

# Slow the target to half speed without changing the robot or PD gains.
python run_replica.py --phase-step-deg 2

# Reverse traversal or test the alternative arm-joint hypothesis.
python run_replica.py --headless --direction CCW
python run_replica.py --headless --arm-joint elbow --cycles 1

# Run a separate reviewed configuration.
python run_replica.py --config configs/replica_candidate.json --headless
```

If the viewer requests MuJoCo's dedicated launcher, use `mjpython run_replica.py`.
The protocol ends after its configured recording interval; closing the viewer
also ends the run and saves any requested outputs.

Viewer colors: **orange** is the tool path implied by the angular commands,
**yellow** is the current commanded tool position, and **blue** is the actual
tool trace. Target positions are computed in separate forward-kinematics scratch
data; visualization does not change the controller or plant state. The yellow
marker follows raw commands rather than the speed-limited internal PD reference.

Both controllers also show an on-screen run panel: PD baseline or frozen RNN
evaluation, speed, direction, cycle/time progress, live angular error, logged RMS,
motor torque use, contacts and the color legend. RNN runs show the checkpoint and
selected epoch when available. `--run-label "Half-speed check"` adds a custom run label;
`--no-hud` hides the information panels. Native sidebars start hidden to leave
room for the robot; Tab / Shift-Tab toggle them when needed. Logged RMS uses command-sampled encoder
readings; it is distinct from the all-physics-step score in training reports.

## What is modeled

- Full Mr Jos robot body geometry, with two controlled motor axes. The other four
  joints are mechanically fixed at the configured home posture.
- Pure motor-coordinate PD: position error plus measured-velocity damping.
  No integral, gravity compensation, inverse-dynamics torque or learning.
- The supplied hardware notebook's angular infinity targets, nominal 45 ms command
  interval, five repetitions, and CW/CCW traversal in separate runs.
- Gear conversion between motor and joint coordinates, estimated rotor inertia,
  and simulated encoders/gyros with configurable assumptions.

The default mapping is base yaw plus shoulder, with a 3:1 ratio on each axis.
These are unconfirmed hypotheses: the notebook conflicts with the stock manual's
wiring and reductions. The elbow option is also a hypothesis, not a correction
established from hardware.

The target is an infinity curve in **angular coordinates**, not a guaranteed
Cartesian pen-tip infinity. The notebook's arm mapping is labeled +/-20 degrees,
but its formula actually commands approximately +/-14.14 degrees.

## Verify the physical robot

Use the [robot verification worksheet](docs/robot_verification.md) with the hardware
team. It lists current settings, source evidence, assumptions and a place to record
verified values, reviewers and dates. Priorities are drive mapping, gearing/signs,
home posture, inactive-joint support, PD gains/units, sensor mounting and timing.

The [experiment guide](docs/replica_experiment.md) explains source conflicts,
modeling choices, output columns and the measurements needed for calibration.
Edit [the configuration](configs/replica_candidate.json) only when a value is
confirmed or when explicitly testing a new hypothesis.

## Checks and results

```bash
python -m checks.check_geometry
python -m checks.check_replica
```

Checks cover source-model forward kinematics, notebook targets/timing, fixed-joint
geometry, motor gearing, pure PD, torque bounds, both directions and seeded sensor
repeatability. Passing these verifies implementation consistency, not hardware
accuracy or good tracking with placeholder gains.

CSV, plot, metadata and generated-model outputs belong in `results/runs/`, which
is ignored by Git. The [results guide](results/README.md) explains their units and
provenance. A compact synthetic regression summary is retained in
`results/reference/replica_candidate_summary.json`.

## Project structure

```text
run_replica.py                    Experiment entry point
configs/replica_candidate.json    Robot/protocol assumptions and source hashes
robot_models/mr_jos_6dof.xml      Source six-axis geometry
robot_models/replica.py           Two-motor plant with inactive joints fixed
controllers/replica_pd.py         Plain PD and bounded motor reference
scenarios/replica.py              Hardware-notebook angular protocol
simulation/replica.py             Physics, observations, logging and plots
simulation/viewer.py              Viewer and actual tool trace
checks/                          Geometry and replica checks
docs/                            Experiment guide and verification worksheet
reference/hardware_protocol.ipynb Supplied hardware program (reference only)
results/                         Output definitions and synthetic baseline
```

The source notebook is retained for provenance; it contains EV3/Pybricks hardware
commands and is not a desktop simulation or a training notebook. The supplied
assembly PDF is not redistributed here; its filename and hash are recorded in
the configuration.

## RNN with BPTT (first trial)

A standalone 32-unit tanh RNN can now replace PD. It receives the same profiled
motor references and encoder feedback, updates at the same 1 ms rate and has the
same motor torque limits. No PD residual or trajectory phase is supplied to it.
Training uses native MuJoCo forward steps with finite-difference dynamics gradients.

Install optional training dependencies in the activated Python 3.11 environment:

```bash
python -m pip install -r requirements-training.txt
python -m checks.check_bptt
python train_rnn.py --epochs 8 --output results/runs/rnn_trial_01

# View the selected trained checkpoint; use the training environment's launcher.
mjpython run_replica.py --controller rnn \
  --checkpoint results/runs/rnn_trial_01/best.pt --phase-step-deg 2
```

Training output directories must be new or empty. PD remains the default and does
not require PyTorch. Existing robot parameters and PD gains are unchanged.

The first eight-epoch trial improved arm tracking but slightly worsened base
tracking at half speed. Held-out speeds also show mixed results: this is a working
training pipeline, not a claim that RNN control is universally better. See the
[training guide, exact protocol and results](docs/rnn_bptt.md).

The next research steps are repeatable controller comparisons, hardware calibration,
and RNN/e-prop. E-prop is not implemented yet; the robot remains unvalidated against
physical recordings.

The superseded easy/hard reaching and Cartesian tracking demos are no longer
part of this repository's current workflow.


## Controlled PD versus RNN speed comparison

With the training dependencies installed, compare frozen controllers without
changing robot parameters or tuning either controller:

```bash
python compare_controllers.py \
  --checkpoint results/runs/rnn_trial_01/best.pt \
  --phase-steps 1 2 3 4 6 8 --cycles 3 \
  --output results/runs/controller_speed_sweep_01
```

Choose a new/empty output directory for each experiment. With the default 45 ms
command interval, these are 0.25x, 0.5x, 0.75x, 1x, 1.5x and 2x target speed.
Every speed is tested in CW and CCW, with the same initial state, motor limits,
reference shaping and 1 ms controller update. Pair checks verify identical model
XML and reference sequences; the RNN checkpoint/weights are verified unchanged.

The report includes full-run and steady-cycle errors (first cycle excluded),
per-axis RMS and maximum errors, motor effort, near-limit fractions, contacts,
raw logs and comparison charts. Speed changes the angular task, not the playback
rate or physical robot. Faster commands can exceed the shared reference shaper's
limits; its contribution is logged separately. The first completed report is
`results/runs/controller_speed_sweep_01/report.md`. This is a comparison of the
current PD gains and one RNN checkpoint, not a hardware-validation claim.

Metric implementation checks: `python -m checks.check_comparison`.
