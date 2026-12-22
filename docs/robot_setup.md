# Two-axis robot model

## Evidence

- The hardware specification gives the base (125 mm, 95 g), arm (220 mm, 75 g), three
  angle/step/speed settings, 30/45/60 ms intervals, CW and CCW, and error formulas.
- The supplied 17.4-second clip shows the actual LEGO assembly. Side views around
  6, 10 and 16 seconds show its support, upper hinge and boom particularly clearly.
- The hardware notebook supplies the angular trajectory formula, assumed
  motor conversion, acceleration limits and logging order. These remain conventions
  to confirm, not calibration measurements.

The video hash and supplied numeric values are recorded in the default
configuration. The footage itself is not copied into the repository.

## What the model represents

The assembly includes the following components.

- A fixed open black support cage, orange bars and lower motor housings.
- A rotating lower assembly with inclined grey/black support and large gear faces.
- An elevated arm-pitch hinge driving a parallel black upper boom with yellow
  internal rail, red upper rail and grey mounted components.
- A fixed grey distal mechanism and reference point below the boom endpoint.

The two actuated joints are base yaw (`j1_base_yaw`) and arm elevation
(`j2_shoulder`) at the upper hinge. The motor housings, gear teeth and cable
details move with their parent assembly. They have no independent joints.

## Measured values versus visual estimates

| Parameter | Value | Evidence and scope |
| --- | --- | --- |
| Lower assembly length | 125 mm | Assumed span from yaw base to upper hinge |
| Lower moving-group mass | 95 g | Motor and fixture inclusion unknown |
| Upper boom length | 220 mm | Assumed span from upper hinge to distal mount |
| Upper moving-group mass | 75 g | Motor and tool inclusion unknown |
| Yaw axis height | 90 mm | Visual estimate |
| Lower assembly inclination | 25° from vertical, leaning away from boom | Visual estimate |
| Neutral upper-boom elevation | 15° above horizontal | Visual estimate, not encoder-zero calibration |
| Distal reference offset | 15 mm forward, 65 mm down from boom end in local coordinates | Visual estimate, not a measured tool offset |
| Two joint axes | Vertical yaw plus upper hinge pitch | Motion/layout interpretation from one view; exact drive mapping pending |
| Inertias | Finite-radius uniform-link approximations | Calculated from supplied masses/lengths, not identified mass distributions |
| Motor/gear parameters | Existing placeholders, including 3:1 conversion | Inherited notebook assumptions, not established by the clip |

Visible motor/sensor/gripper pieces add **zero extra mass**. The supplied values
are assigned to the two explicit moving-body inertials. This avoids inventing
component masses, but it does not establish that the complete real moving
assemblies weigh 95 g and 75 g. Coarse hidden link shapes handle collisions;
visual details do not generate spurious self-collisions.

The template is parameterized: changing lengths/masses in config changes the
compiled plant and its inertias. Video-derived pose/offset values are editable
in the same geometry block.

## Tracking protocol

The default trajectory advances 4° every 60 ms. Each 360° loop takes 5.4 s,
close to the observed repetition time in the video. The original notebook
requests a 45 ms wait per command. The actual hardware timestamps and delays
remain unconfirmed.

Both simulated motors use Kp = 0.18 N·m/rad and Kd = 0.012 N·m·s/rad.
These gains reduced oscillations in delayed-feedback trials. The default run
uses fresh measurements. Set `--feedback-delay-ms 60` to delay both position
and velocity by 60 ms.

All three angle/step/speed rows are tested at 45, 30 and 60 ms in CW and CCW
(18 conditions). Plain motor-coordinate PD has no integral or compensation.
Command/logging intervals remain distinct from the assumed 1 ms physics/PD loop.

Notebook defaults interpret X/Y as symmetric range labels, Step as trajectory
phase advance, and speeds as motor-shaft deg/s. The Y formula reaches about
0.707 times its label. These conventions are explicit assumptions, not resolved
by the video. `--speed-basis joint` and the documented `actual_amplitudes` config
option support explicit alternative interpretations. No delay, gain, gearing or
calibrated noise value is inferred from the video.

Tracking statistics include RMSE, per-axis lowest-error-95% trimmed RMSE, max absolute
error, and mean per-series full cross-correlation lag. The trimmed statistic is
not a confidence interval; lag is a tracking diagnostic, not a measured network
latency. Error scores are not improved by shifting trajectories.

## Validation and remaining work

The model was rendered and visually inspected against the supplied clip. The
README preview is an actual MuJoCo rendering of the default model at its neutral
pose, not an image-generation mockup. Generate fresh previews with:

```bash
python -m checks.render_replica --output results/runs/preview
```

Checks cover two physical DOFs, supplied moving-group masses, analytic endpoint
kinematics, geometry parameter propagation, massless/non-colliding visuals, all
18 one-cycle conditions, torque/contact bounds, speed units and statistics.
A one-cycle synthetic summary
is stored in `results/reference/replica_candidate_summary.json`.

To validate the physical match, confirm pivot-to-pivot measurements, lower/upper
mass scope, exact driven joints, zero/limits, gearing, controller settings and
timestamped joint response. Detailed silhouette alone does not establish dynamic
accuracy. Use the verification worksheet to record confirmed values.
