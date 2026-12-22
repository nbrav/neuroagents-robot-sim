# Hardware confirmation worksheet

Fill this in before treating the two-axis simulation as a validated replica.

| Item | Current value or assumption | Confirmed value / evidence |
| --- | --- | --- |
| Base dimension/mass | 125 mm / 95 g; assigned to inclined lower assembly | What components and endpoints does this describe? |
| Arm dimension/mass | 220 mm / 75 g; assigned to upper boom | Does this include motor/tool/payload? |
| Axes | Base yaw and elevated boom pitch, inferred from video | Photo/sketch with both rotation axes |
| Zero posture | Lower support inclined 25°, boom elevation 15° at encoder zero (visual estimates) | Physical home/encoder-zero procedure |
| Travel | Unbounded simulated hinges | Safe physical min/max angles |
| Gear ratios/signs | 3:1 and +1/+1, inherited | Motor revolutions per joint revolution, signs |
| Ports | C base, B arm from notebook | Actual brick, motor and port assignments |
| Motor types/limits | Estimated torque and rotor inertia | Motor model and measured behavior |
| Gains | Kp = 0.18 and Kd = 0.012 for both motors | Actual Kp/Kd, units, D convention and output type |
| Speed settings | 180/80 or 100/80 °/s, treated as motor units | Motor-shaft or joint-output values? |
| X/Y labels | Symmetric notebook range mapping | Intended limits or actual amplitudes? |
| Step | 4°/2° of trajectory phase | Phase advance or actual joint-angle increment? |
| 45/30/60 ms | Command and logging interval | Target update, recording, inner servo, or other? |
| Cycle count/acceleration | Five and notebook values inherited | Actual protocol values |
| Gyros/encoders | Configurable mounts, no default noise | Mounting, sign, calibration, resolution, drift |
| Link thickness/inertia | Uniform rod inertias and capsule collision shapes | Cross-sections and mass distribution |
| Stand height | Provisional 90 mm | Physical mounting/reference height |
| Tool | Grey distal assembly appearance; reference 15 mm forward / 65 mm down (estimated) | Actual tool length, mass, payload |
| “95 CI” statistic | Trimmed RMSE per supplied code | Keep trimmed statistic, or request a true interval? |
| Trial evidence | No new hardware recordings | CSV with timestamps, settings and series identifiers |

Record the reviewer/date and config revision with confirmed values. Keep estimates
explicit and validate against separate hardware trials after identification.
