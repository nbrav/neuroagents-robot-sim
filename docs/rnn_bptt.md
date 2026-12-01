# First recurrent-controller trial: native MuJoCo BPTT

The physical configuration remains unchanged and uncalibrated. This experiment
trains a standalone recurrent controller in the same two-joint simulator as PD.
No learned physics surrogate, PD residual, inverse-dynamics torque or phase input
is used by the policy. E-prop is not implemented yet.

## Controller and comparison contract

- Six normalized inputs: two profiled motor-angle references, two motor encoder
  angles and two motor velocities. Both PD and RNN receive the same signals.
- A 32-unit tanh recurrent layer, with a two-output linear readout and tanh torque
  bounds. Limits are the same 0.20/0.50 motor-shaft N m used by PD.
- Physics and controller update at the original 1 ms interval. Raw task commands
  still update every 45 ms, using the same speed/acceleration reference shaper.
- Recurrent state resets at episode start. No true tool position, phase, future
  target or gravity term is supplied to the controller.
- The robot config file and existing PD gains are not modified by training.

`ReplicaExperiment` now accepts a controller adapter. Without one, the existing
PD path is unchanged. The normal viewer and logging work with either controller.

## Gradient through the plant

`training/dynamics.py` wraps the original MuJoCo transition in a PyTorch custom
backward operation. Forward calls native MuJoCo. Backward uses centered finite-
difference state/control Jacobians from `mjd_transitionFD`; these are numerical
physics derivatives, not automatic differentiation of MuJoCo's implementation.

For the current two-hinge, zero-activation plant the differentiable state is
joint position and velocity (four values), and the action is two motor torques.
The bridge resets scratch data for every transition. It is validated against the
native sequential PD rollout and against numerical gradients of short closed-loop
recurrent rollouts. Contacts/limits can make finite-difference derivatives less
reliable; the reported test rollouts had no contacts.

The first implementation is CPU float64 only. Nonzero encoder noise or
quantization is rejected for training rather than silently differentiating a
different observation model. Gyros remain unused by both controllers.

## Initialization, training and data splits

The default optional initialization is 150 supervised updates imitating clipped
PD torques from nominal-home CW/CCW rollouts. This is disclosed warm-up, not the
tracking-error training objective. Use `--warmup-steps 0` for a scratch-initialized
trial. Initial, warm-up, last and selected checkpoints are saved separately.

Closed-loop training then optimizes normalized raw angular tracking error, with
small normalized torque and torque-change penalties (both 1e-4). Reference shaping
is identical for PD and RNN. Position errors are measured against the current raw
commands, not an optimally shifted curve or the controller's shaped reference.

Truncated BPTT uses 500 ms windows by default, carrying physical/recurrent states
forward but detaching both at window boundaries. Adam learning rate is 0.001;
gradient norm is clipped to 1. The initial trial used eight epochs, one full cycle
per direction per epoch at phase step 2 (approximately half speed).

Checkpoint selection uses average normalized angle error in CW/CCW validation
runs with a fixed initial-posture offset of [2, -1] degrees. That offset is not
used in gradient rollouts or imitation warm-up. Contacts add a selection penalty.

After selection, frozen policies are evaluated at the nominal home in both
directions, at phase steps 2, 4 and 1. Speeds 4 and 1 are held out from training
and checkpoint selection in the default half-speed trial. Nominal-home speed-2
evaluation is a training-distribution replay, not a generalization claim.

## Install and run

Activate a Python 3.11 environment, then run from the repository root:

```bash
python -m pip install -r requirements-training.txt

# Checks finite-difference gradients, native physics parity and checkpoint replay.
python -m checks.check_bptt

# Reproduce the first trial. Output must be a new/empty directory.
python train_rnn.py --epochs 8 --output results/runs/rnn_trial_01

# View a trained controller with exactly the same simulator and target overlay.
mjpython run_replica.py --controller rnn \
  --checkpoint results/runs/rnn_trial_01/best.pt --phase-step-deg 2

# Headless replay and standard simulator outputs.
python run_replica.py --controller rnn \
  --checkpoint results/runs/rnn_trial_01/best.pt --phase-step-deg 2 \
  --headless --cycles 1 --csv results/runs/rnn_replay.csv \
  --plot results/runs/rnn_replay.svg
```

The original PD simulation does not require PyTorch. The dedicated viewer launcher
must come from the activated training environment so it can import PyTorch.
Checkpoints reject mismatched robot parameters/timing or a changed geometry XML;
trajectory speed and direction can be varied for evaluation.

## First trial results (seed 7, eight epochs)

RMS errors below include the full cycle, including initial transients. Scores
are computed every physics step against time-aligned commands. This differs from
the older command-sampled five-cycle summary, so compare only matched rows here.

| Phase step / direction | PD base RMS (deg) | RNN base RMS (deg) | PD arm RMS (deg) | RNN arm RMS (deg) |
| --- | ---: | ---: | ---: | ---: |
| 2 / CW (training speed) | 7.59 | 8.15 | 5.16 | 3.33 |
| 2 / CCW (training speed) | 7.59 | 8.30 | 4.73 | 3.23 |
| 4 / CW (held-out faster) | 33.85 | 35.22 | 13.75 | 12.51 |
| 4 / CCW (held-out faster) | 33.84 | 32.23 | 13.15 | 12.21 |
| 1 / CW (held-out slower) | 2.95 | 4.59 | 2.94 | 2.19 |
| 1 / CCW (held-out slower) | 2.95 | 4.34 | 2.71 | 2.20 |

All listed evaluations had zero contacts. The selected checkpoint was epoch 8.
The first imitation warm-up alone was poor; tracking improved during BPTT. The
saved initialization ablation distinguishes random initialization, warm-up and
the selected trained model.

The RNN improves arm tracking in these trials but often worsens base tracking.
It is not yet a uniformly better controller. This is one simulation seed on an
uncalibrated plant, with placeholder PD gains. Multiple training seeds, a reasonably
tuned PD baseline and broader held-out trials are needed for a strong comparison.

## Artifacts and next steps

Each run directory contains checkpoints, resolved settings, training/validation
metrics, `summary.json`, and paired PD/RNN CSVs and plots. Generated files remain
under ignored `results/runs/`; trained weights are not part of source control.
A compact first-trial record is retained in `results/reference/rnn_bptt_trial.json`.

Next: examine lag and per-axis trade-offs, tune/benchmark both methods fairly,
repeat training seeds and add independent evaluation conditions. Keep plant
calibration separate from controller tuning. Implement e-prop only after agreeing
the exact recurrent architecture, learning signals and comparison protocol.
