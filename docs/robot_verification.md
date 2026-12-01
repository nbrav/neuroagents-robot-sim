# Robot replica: hardware verification worksheet

**Purpose:** agree the physical robot's configuration before calibrating the
simulation or designing RNN controllers. This document can be shared independently.

**Current status:** simulation candidate only; no hardware values have been
confirmed. A value appearing in a notebook/manual is source evidence, not proof
that it describes the assembled robot.

Review date: __________  Reviewers: __________  Robot/build ID: __________

In the final column, record the actual value plus who verified it, the date and
supporting evidence (photo, code setting, measurement or recording).

## 1. Resolve these first

| Detail | Current replica setting or evidence | Status | Verified hardware value / evidence |
| --- | --- | --- | --- |
| Build revision | Mr Jos MOC-76666 v2.1 assembly manual | Supplied manual; modifications unknown | Pending |
| Controlled base joint | J1 base yaw | Assumed from notebook label | Pending |
| Controlled arm joint | J2 shoulder; J3 elbow available as alternative | Unknown; must identify physically | Pending |
| Base motor connection | Notebook port C | Conflicts with stock manual | Pending |
| Arm motor connection | Notebook port B | Joint/brick ambiguous | Pending |
| Number of EV3 bricks in use | Notebook uses one local brick; manual uses two | Source conflict | Pending |
| Base gear reduction | 3 motor turns per output turn | Notebook conversion; physically unverified | Pending |
| Arm gear reduction | 3 motor turns per output turn | Notebook conversion; physically unverified | Pending |
| Positive directions | +1 motor-to-joint sign on both axes | Assumed | Pending |
| Physical zero/home posture | J1-J6 = [0, -15, 20, 0, -20, 0] degrees in simulation conventions | Inherited simulation assumption | Pending |
| Other four joints | Mechanically fixed at home | Assumed; actual joints may be locked, braked, held or free | Pending |
| Controller | Plain PD | Requested baseline; exact implementation/gains unknown | Pending |
| Command/output interface | Simulated motor-shaft torque | Actual output may be torque, PWM/voltage, speed or angle target | Pending |

**Why the mapping matters:** with stock manual wiring, port C on the left brick
is J4 arm roll, not J1 base yaw. Port B is J3 elbow on the left brick and J1 base
yaw on the right brick. The supplied notebook labels cannot resolve this alone.

## 2. Motor and controller settings

Pair values are ordered **base, arm**. Numerical simulation gains/limits below
are placeholders, not fitted motor specifications.

| Detail | Current replica value | Status | Verified hardware value / evidence |
| --- | --- | --- | --- |
| Kp | [0.9, 1.4] N m/rad in motor coordinates | Placeholder | Pending |
| Kd | [0.10, 0.18] N m s/rad in motor coordinates | Placeholder | Pending |
| Derivative term | Minus Kd times measured motor velocity | Assumed; confirm D on error vs measurement | Pending |
| Integral term | None | Confirm actual implementation | Pending |
| Gravity/inverse-dynamics/feedforward torque | None | Plain PD baseline | Pending |
| Motor torque limits | [0.20, 0.50] N m | Estimates | Pending |
| Motor rotor inertias | [0.0002, 0.0002] kg m2, reflected by gear ratio squared | Estimates | Pending |
| Motor classes | Stock manual: medium base, large shoulder/elbow | Current assembled motors unconfirmed | Pending |
| Motor target speeds | [180, 80] degrees/s | Notebook run_target arguments | Pending |
| Motor target accelerations | [400, 200] degrees/s2 | Notebook control limits | Pending |
| Target shaping | Online speed/acceleration-limited reference | Approximation of run_target behavior | Pending |
| PD update period | 1 ms in simulation | Assumed; not inferred from notebook wait | Pending |
| Encoder velocity used by PD | Ideal simulated motor velocity | Actual velocity estimation/filter unknown | Pending |
| Saturation / anti-windup / filters | Torque clipping; no integral | Hardware details unknown | Pending |
| Backlash / compliance / friction | Rigid gear mapping; inherited passive XML damping; no fitted extra effects | Not identified on hardware | Pending |
| Battery / power supply | Not modeled | Voltage/load dependence unknown | Pending |

**Units to confirm:** record whether hardware gains act on motor angles or output
joint angles, whether angles are degrees or radians, and whether effort is N m,
PWM percentage or another quantity. The same numeric Kp/Kd in different units is
not the same controller.

## 3. Geometry, support and tool

| Detail | Current replica value | Status | Verified hardware value / evidence |
| --- | --- | --- | --- |
| Shoulder height | 165 mm | Existing model/designer code | Pending |
| Upper-arm spacing | 168 mm | Existing model/designer code | Pending |
| Elbow offset | 47 mm | Existing model/designer code | Pending |
| Forearm-related offset | 152 mm | Existing model/designer code | Pending |
| Wrist-to-tool reference | 115 mm | Includes chosen tool reference; actual attachment unknown | Pending |
| End effector | Simplified fixed fork and tool_tip point | Actual pen/tool not measured | Pending |
| Link/motor masses and mass distribution | Simplified XML estimates | Not calibrated | Pending |
| Joint inertia, damping and travel bounds | Inherited model values | Mostly provisional | Pending |
| Base mounting | Fixed to the world | Verify physical support | Pending |
| Cable routing and cable travel restrictions | Not simulated | Manual shows routed cables | Pending |
| Wrist motor coupling | Not represented dynamically while inactive axes are fixed | Confirm whether wrist joints move during experiment | Pending |
| Flexibility and collision geometry | Rigid simplified links | LEGO flex/clearances not measured | Pending |

## 4. Sensors and timing

| Detail | Current replica value | Status | Verified hardware value / evidence |
| --- | --- | --- | --- |
| Base gyro connection | S1 | Notebook | Pending |
| Arm gyro connection | S3 | Notebook | Pending |
| Base gyro mount | Base-yaw body, local +Z axis | Assumed | Pending |
| Arm gyro mount | Shoulder local -Y; elbow hypothesis local +Y | Assumed | Pending |
| Gyro zero/drift procedure | Simulated zero angle at start | Notebook resets and waits 1.5 s; hardware behavior unknown | Pending |
| Gyro noise and drift | Zero by default | Unknown, not measured perfect | Pending |
| Motor encoder quantization/noise | Zero by default | Unknown | Pending |
| Feedback delay / communication latency | No identified delay model | Need timestamps/measurements | Pending |
| Command/log period | Nominal 45 ms | Notebook wait plus additional real execution overhead | Pending |
| Physics timestep | 1 ms | Simulation integration choice | N/A unless changing simulator |
| Sensor failures | No default failures | Notebook reuses last gyro value on read errors | Pending |

## 5. Trajectory and logged data

| Detail | Current replica protocol | Status | Verified hardware value / evidence |
| --- | --- | --- | --- |
| Target type | Angular infinity sequence, not a Cartesian pen-tip path | Notebook | Pending |
| Base mapping bounds | -60 to +60 degrees | Notebook | Pending |
| Arm mapping bounds | -20 to +20 degrees | Notebook labels | Pending |
| Actual arm target amplitude | Approximately +/-14.142 degrees | Derived from notebook formula; +/-20 is not attained | Pending |
| Phase start / increment | 90 degrees / 4 degrees | Notebook | Pending |
| Repetitions | Five complete phase cycles | Notebook | Pending |
| Direction | CW or CCW in separate runs | Notebook; no periodic alternation within one run | Pending |
| Samples per default recording | 451 | Exact notebook range | Pending |
| Nominal recording duration | 20.295 s at 45 ms/sample | Excludes real I/O overhead | Pending |
| Reading order | Issue target, read current angles without waiting for arrival | Notebook | Pending |
| Initial calibration wait / final return | Outside simulated recorded portion | Present in notebook but not logged | Pending |
| First four CSV columns | Angular targets and gear-normalized encoder readings, degrees | Notebook | Pending |
| Gyro speed columns | Zeros in original eight-column format | Placeholder fields, not measured zero speed | Pending |
| Timestamps | Added by simulator | Physical CSV needs measured timestamps | Pending |
| Independent tool position | Simulated truth available for evaluation only | Physical tracking method unknown | Pending |

## 6. Stock-design reference: do not apply without checking

The manual's page 75 supplies wiring/motor labels. Reductions below are calculated
from the designer program's constants; they are not measured on the current build.

| Joint | Function | Manual motor / connection | Designer reduction (motor/output) | Verified hardware value / evidence |
| --- | --- | --- | --- | --- |
| J1 | Base yaw | Medium / right brick B | 11.667 | Pending |
| J2 | Shoulder pitch | Large / left brick A | 42 | Pending |
| J3 | Elbow pitch | Large / left brick B | 29.167 | Pending |
| J4 | Arm roll | Medium / left brick C | 8.333 | Pending |
| J5 | Wrist bend | Medium / left brick D | 10 | Pending |
| J6 | Tool roll | Medium / right brick A | 7 | Pending |

Some designer-code comments refer to other revisions, notably J4. Exact physical
gearing, including all stages and wrist coupling, takes priority over these values.

## Evidence and next action

Sources: the supplied `reference/hardware_protocol.ipynb`,
`MOC-76666_Mr_Jos_6dof_by_mr_jos_v2.1.pdf` (pages 75-78 and 83), existing
`robot_models/mr_jos_6dof.xml`, and the
[designer program](https://github.com/Mr-Jos-Technic/Lego-EV3-6DoF/blob/main/6dof_left_accurate.py).
Hashes and editable settings: [replica configuration](../configs/replica_candidate.json).
Modeling and run instructions: [replica experiment guide](replica_experiment.md).

First collect a port/mounting photo, home-pose photo, actual PD implementation and
one timestamped recording with the exact program/settings. Then identify motor and
mechanical response and validate on a separate recording. Mark hardware values as
confirmed only after review; a successful simulator test does not confirm them.
