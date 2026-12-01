# Robot replica experiment: assumptions and confirmation checklist

**Status: runnable candidate, NOT a hardware-validated match.**

The drive mapping and PD gains are not yet known. No simulation accuracy claim
can be made for the physical robot until those and its measured response are
confirmed. The repository now focuses solely on this replica experiment.

For a standalone worksheet, use [the robot verification tables](robot_verification.md).

## What this experiment actually matches

`run_replica.py` reproduces the **logged tracking portion of the supplied notebook**:
angular infinity targets, sample ordering, nominal 45 ms command intervals,
CW/CCW traversal, motor-angle gear conversion, and the eight original CSV columns.
It uses the existing Mr Jos six-axis body geometry with exactly two movable joints
and two motor actuators. Four inactive joint rotations are baked into the body
transforms, making those joints mechanically fixed. No extra controllers hold them.
This must be changed if the physical inactive axes are free or actively controlled.

Control is plain motor-coordinate PD:

`motor_torque = Kp * (profiled_motor_angle - encoder_angle) - Kd * encoder_velocity`

There is **no integral, inverse dynamics, gravity compensation, feedforward torque,
learning or automatic tuning**. An online speed/acceleration-limited reference
approximates `run_target`; its exact internal behavior is unconfirmed. D acts on
measured velocity. Gain values, units and this derivative convention are assumptions.
The user's description establishes PD as the intended baseline; the notebook itself
does not supply the gains or inner-loop details.

The earlier reaching and Cartesian tracking demos have been removed from the
current project. They used different tasks/compensation and are not this plain
PD baseline. The historical committed source remains available through Git.

## Source record

- Supplied notebook: `reference/hardware_protocol.ipynb`.
- Supplied assembly manual: `MOC-76666_Mr_Jos_6dof_by_mr_jos_v2.1.pdf`, especially
  pages 75-78 (wiring/photos) and 83 (electronics parts).
- Existing geometric model: `robot_models/mr_jos_6dof.xml`.
- Designer reference code:
  https://github.com/Mr-Jos-Technic/Lego-EV3-6DoF/blob/main/6dof_left_accurate.py

Exact supplied-file hashes are in `configs/replica_candidate.json`. The PDF is not
redistributed in the repository. A supplied program establishes what was written,
not that those settings match the current physical build.

## Current settings and evidence

| Detail | Candidate value | Evidence/status |
| --- | --- | --- |
| Physical geometry | Existing 6-axis Mr Jos model | Same design family; link dimensions/tool offset not measured on the physical build |
| Active base drive | J1 base yaw | Assumed from notebook label `base_motor`; actual port-to-joint mapping unknown |
| Active arm drive | J2 shoulder | Unconfirmed default; `--arm-joint elbow` tests J3 instead |
| Other joints | Welded at home | Assumption; confirm brakes, locks or active holding on real robot |
| Absolute home, J1-J6 | [0, -15, 20, 0, -20, 0] degrees | Inherited simulation posture; NOT measured hardware zero |
| Notebook ports | C base; B arm; S1/S3 gyros | Explicit notebook settings; conflict with stock manual wiring |
| Gear ratios | 3 motor revolutions per output revolution, both axes | Explicit notebook conversion; physical ratios unconfirmed |
| Motor-to-joint signs | +1, +1 | Assumed; motor positive angle may mean negative anatomical joint angle |
| PD proportional gains | [0.9, 1.4] N m/rad, motor coordinates | Placeholder; not measured hardware/confirmed gains |
| PD derivative gains | [0.10, 0.18] N m s/rad, motor coordinates | Placeholder, D on measured velocity |
| Motor torque limits | [0.20, 0.50] N m | Estimates; not calibrated EV3 motor specifications |
| Reflected rotor inertia | Each motor 0.0002 kg m2, reflected by gear ratio squared | Estimate, added to existing output armature |
| Commanded angle labels | Base +/-60 degrees; arm +/-20 degrees | From notebook range mapping |
| Actual arm target amplitude | Approximately +/-14.142 degrees | Exact notebook formula never reaches normalized +/-0.5 vertical bounds |
| Phase progression | 90 to 1890 degrees in 4-degree steps; reverse order for CCW | Exact default notebook `range` |
| Recording length | 451 commands; nominal 20.295 seconds | 451 x 45 ms, ignoring hardware I/O overhead |
| Target update/log interval | 45 ms | Notebook `wait(45)` plus additional real execution time, currently unmeasured |
| Simulation/PD interval | 1 ms | Assumed inner loop; 45 ms is NOT evidence of the actual PD update rate |
| Motor reference speeds | [180, 80] degrees/second | Notebook `run_target` arguments for its default range |
| Motor reference accelerations | [400, 200] degrees/second2 | Notebook control limits; shaping implementation approximated |
| Base gyro | Base-yaw body, local +Z | Assumed mounting, not verified against photo/measurement |
| Arm gyro | Shoulder body, local -Y; elbow hypothesis uses local +Y | Assumed mounting |
| Gyro/encoder imperfections | Zero modeled noise, drift and quantization by default | Unknown; zero does NOT mean measured perfect hardware |
| Transmission | Rigid ideal gear mapping | Real friction/backlash/compliance not identified; old hard-mode values are NOT imported as measurements |
| Tool | Existing fixed-fork `tool_tip` | Actual pen/attachment and offset unknown |

Gear ratio acts through MuJoCo's actuator gear: output torque equals signed gear
ratio times motor torque. Encoder angle is signed gear ratio times joint motion
relative to the assumed home. The notebook's commands and encoder-derived angles
are normalized by the positive gear ratio, as in its code. Changing `motor_sign`
therefore changes the anatomical direction of a positive notebook command.

Geometry lengths remain 165 mm shoulder height, 168 mm upper arm, 47 mm elbow
offset, 152 mm forearm-related offset and 115 mm wrist-to-tool reference. These
match the designer code constants, not a measurement of the assembled robot.
Masses, inertias, damping and collision simplifications are inherited estimates.

## Source conflicts to resolve first

The manual's page 75 lists two EV3 bricks:

| Joint | Function | Manual motor/port | Designer-code reduction, motor/output |
| --- | --- | --- | --- |
| J1 | Base yaw | Medium, right brick B | 4200/360 = 11.667 |
| J2 | Shoulder pitch | Large, left brick A | 15120/360 = 42 |
| J3 | Elbow pitch | Large, left brick B | 10500/360 = 29.167 |
| J4 | Arm roll | Medium, left brick C | 3000/360 = 8.333 |
| J5 | Wrist bend (called yaw arm in manual) | Medium, left brick D | 3600/360 = 10 |
| J6 | Tool roll | Medium, right brick A | 2520/360 = 7 |

Ratios above come from designer-program constants, NOT measured gear counts on
the physical build; some source comments refer to other revisions (notably J4).
The physical wrist also requires coupled motor/joint conversion. It is not
identified by simply giving each simulated joint an independent motor.

the supplied notebook instead assumes C = base, B = arm, a single local brick, two
added gyros, and a shared ratio of 3. Those facts cannot be reconciled with the
stock wiring automatically. **Do not replace 3 by the designer ratios or choose
a physical joint silently.** The candidate defaults are hypotheses to test.

## Questions for the hardware team

Please fill in the actual values; a short video/photo of the ports and the starting
pose would resolve several items at once.

| Question | Hardware-confirmed answer |
| --- | --- |
| Is the robot exactly manual v2.1? What was modified? | Pending |
| Which brick/port drives the notebook's `base_motor` (C), and which physical joint? | Pending |
| Which brick/port drives `arm_motor` (B): shoulder, elbow or something else? | Pending |
| Actual gear ratio and positive direction for each controlled axis? Does 3 include every gear stage? | Pending |
| Are the other four joints locked, braked, actively held or free? At what angles? | Pending |
| Physical starting/home posture and how encoder zero is established? | Pending |
| PD Kp/Kd values, units and implementation; motor-side or joint-side error? D on error or measured velocity? | Pending |
| PD output: torque, voltage/PWM duty, motor speed or angle setpoint? Any compensation or integral term? | Pending |
| Inner PD update rate, command rate, measured timestamps and communication delays? | Pending |
| Motor types, gearing, speed/acceleration limits and observed torque/current limits? | Pending |
| Gyro mounting bodies, axis orientation, sign and reset/calibration procedure? | Pending |
| Pen/tool photo and distance from wrist axis to measured tip? | Pending |
| Has `ARM_MIN/MAX = +/-20` intentionally produced +/-14.14-degree targets? | Pending |
| One CSV plus its exact program/settings, ideally including timestamps? | Pending |

For plant identification, useful additional recordings are slow moves and small
step responses on each axis separately, at multiple postures, including holding
under gravity and reversing direction. Use the physical robot's established safe
procedure and confirmed travel limits. Record motor targets, encoder angles,
independent gyro angles, timestamps and, if available, effort/current or PWM.

## Run and inspect

Run commands from the repository root:

```bash
# Print the exact current assumptions without running physics.
python run_replica.py --describe

# Full notebook recording protocol with plain PD.
python run_replica.py --headless --csv results/runs/replica_candidate.csv \
  --plot results/runs/replica_candidate.svg

# Interactive robot viewer; use MuJoCo's dedicated launcher if required.
mjpython run_replica.py

# Explicit alternative hypothesis, not a claim that the real robot uses J3.
python run_replica.py --headless --arm-joint elbow --direction CCW --cycles 1

python -m checks.check_replica
```

Edit/copy `configs/replica_candidate.json` and use `--config` to enter confirmed values.
Do not label it hardware-validated just because the simulation runs.

The CSV's first eight headers match the notebook, followed by timestamps, phase,
profiled references, motor encoder angles, true joint angles, motor torques, simulated
gyro rates, actual tool XYZ and contacts. The first eight angle values are in
degrees, NOT Cartesian metres. `gyro_speed_x/y` remain zero placeholders exactly
as in the notebook; `sim_gyro_rate_x/y_deg_s` hold the simulated rates.

Gyros integrate local body angular velocity along the configured mount axes;
they are not copies of encoder angles. Their mount and sensor errors are still
assumptions. Only cached encoder observations feed PD. Tool truth is evaluation
only. The output contains synthetic observations, not measured hardware CSV.

Each saved CSV has a `.metadata.json` sidecar containing the resolved config,
seed, versions, hashes and an explicit `hardware_validated: false` marker, plus
`.model.xml` containing the exact generated two-DOF plant. SVG compares angular
targets/encoder observations and the actual tool projection. **No desired Cartesian
infinity path is invented.** Initial calibration wait and the unlogged return-to-
center routine are outside the recording and are not simulated.

## What constitutes a well-matched robot simulation

1. Confirm active axes, home, gearing/signs, inactive-joint support and tool geometry.
2. Match feedback and PD/control-interface units to the actual program.
3. Fit physical response from recorded single-axis motions and reversals.
4. Validate on separate recordings, with the same commands and timestamps.
5. Agree acceptable angle, timing and tool-position errors before claiming a match.

Today completes a source-traceable, configurable candidate and a repeatable
protocol, not those pending hardware measurements. Placeholder gains are not tuned
until a chosen tracking score looks good: that would confuse controller design
with identifying the physical robot.

A first standalone RNN/BPTT trial is now available; see [the training guide](rnn_bptt.md).
It uses the same plant, reference shaping, encoder feedback, action limits and
controller timing as PD. The native MuJoCo gradient bridge is validated on the
current deterministic plant. RNN/e-prop and hardware validation remain future work.


## Viewer target overlay

The orange outline shows the tool path implied by the raw angular command sequence.
A yellow marker shows the current commanded tool position; blue shows the actual
tool trace. Forward kinematics uses private scratch data and cannot affect physics,
feedback, logged measurements or PD torques. The marker follows raw notebook
commands, not the speed/acceleration-limited servo reference. The resulting spatial
path need not be a planar infinity loop: the experiment still commands angles.
