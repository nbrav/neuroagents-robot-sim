# Recurrent control with MuJoCo and backpropagation through time

For the 65-model comparison, use the [delay study](delay_study.md).
This guide describes the standalone single-network trainer.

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
  update every 60 ms by default, using the same speed/acceleration reference shaper.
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
The bridge resets scratch data for every transition. The integration check compares it with the
native sequential PD rollout and against numerical gradients of short closed-loop
recurrent rollouts. Contacts/limits can make finite-difference derivatives less
reliable. Inspect the contact count for each run.

The first implementation is CPU float64 only. Nonzero encoder noise or
quantization is rejected for training rather than silently differentiating a
different observation model. Gyros remain unused by both controllers.

## Initialization, training and data splits

The default optional initialization is 150 supervised updates imitating clipped
PD torques from nominal-home CW/CCW rollouts before optimizing tracking error. Use `--warmup-steps 0` for a scratch-initialized
trial. Initial, warm-up, last and selected checkpoints are saved separately.

Closed-loop training then optimizes normalized raw angular tracking error, with
small normalized torque and torque-change penalties (both 1e-4). Reference shaping
is identical for PD and RNN. Position errors are measured against the current raw
commands, not an optimally shifted curve or the controller's shaped reference.

Truncated BPTT uses 500 ms windows by default, carrying physical/recurrent states
forward but detaching both at window boundaries. Adam learning rate is 0.001;
gradient norm is clipped to 1. The example below uses eight epochs, one full cycle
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

# Train the controller. Output must be a new/empty directory.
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

The PD simulation does not require PyTorch. The dedicated viewer launcher
must come from the activated training environment so it can import PyTorch.
Checkpoints reject mismatched robot parameters/timing or a changed geometry XML;
trajectory speed and direction can be varied for evaluation.

## Train one model with delayed feedback

```bash
python train_rnn.py --phase-step-deg 4 --epochs 8 --feedback-delay-ms 60 --output results/runs/single60
python compare_controllers.py --checkpoint results/runs/single60/best.pt --feedback-delay-ms 60 --cycles 5 --phase-steps 4 --output results/runs/paired60
```

The single-network trainer uses the configured delay for imitation, BPTT,
validation and testing. The multi-seed study shares a zero-delay warm-up
within each seed. Both delay position and velocity together and score against
the current command. The measurement history survives window boundaries,
with its old gradients detached. Set the delay explicitly again during replay.

## Evaluate a trained controller

Run `python compare_controllers.py --help` for the paired PD/RNN speed sweep.
Keep the configuration, starting posture, trial length and error sampling rate
the same when comparing controllers. Report the training seed and distinguish
training speeds from held-out evaluation conditions.

Training saves checkpoints, resolved settings, training and validation metrics,
a summary and paired controller logs under the chosen run directory. New runs
stay under the ignored `results/runs/` directory. The saved selection is bundled
separately in `results/reference/delays/study.zip`.
