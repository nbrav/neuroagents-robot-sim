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

# Watch the robot; the blue trace shows actual tool motion.
python run_replica.py

# Record the full five-cycle protocol and an angular-tracking plot.
python run_replica.py --headless --csv results/runs/replica.csv \
  --plot results/runs/replica.svg

# Reverse traversal or test the alternative arm-joint hypothesis.
python run_replica.py --headless --direction CCW
python run_replica.py --headless --arm-joint elbow --cycles 1

# Run a separate reviewed configuration.
python run_replica.py --config configs/replica_candidate.json --headless
```

If the viewer requests MuJoCo's dedicated launcher, use `mjpython run_replica.py`.
The protocol ends after its configured recording interval; closing the viewer
also ends the run and saves any requested outputs.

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

## Controller development

Next: confirm the robot configuration, identify its response from timestamped
recordings, and validate against separate hardware runs. Then compare the PD
baseline with an RNN trained by BPTT and an RNN trained with e-prop. These learned
controllers are not implemented yet. Their action units, feedback, timing and
plant-gradient strategy must be agreed before training.

The superseded easy/hard reaching and Cartesian tracking demos are no longer
part of this repository's current workflow.
