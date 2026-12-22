# PD and recurrent control with delayed feedback

The [results table](../results/reference/delays/results.md) compares five training
strategies with PD on the detailed two-axis arm. All reported runs are simulations.
Hardware calibration is still pending.

![Tool-path RMSE across delayed feedback conditions](../results/reference/delays/tool_tracking.png)

## Restore and replay

Use an activated Python 3.11 environment at the repository root.

```bash
python -m pip install -r requirements-training.txt
python -m experiments.delays report
python -m checks.check_delays
```

The report command restores the 65 selected checkpoints, training histories
and trial measurements from the bundled archive. It rebuilds the tables and
figure files in `results/runs/delays_report/`. Neither training nor a compiler
is required. The check compares the rebuilt tables to the saved results,
loads every checkpoint and checks the overlap with the PD sweep.

Try the same 100 ms delay with PD and the network trained at 100 ms.

```bash
mjpython run_replica.py --feedback-delay-ms 100
mjpython run_replica.py --controller rnn --checkpoint results/runs/delays_report/models/s7/100/best.pt --feedback-delay-ms 100
```

Use `python` if your environment uses the standard viewer launcher. For a
terminal-only replay, use `python` and append `--headless`. For example, this
tests the random-delay model outside its training range.

```bash
python run_replica.py --headless --controller rnn --checkpoint results/runs/delays_report/models/s7/random/best.pt --feedback-delay-ms 200
```

Change `s7` to any seed from `s7` through `s11`. The next folder names the
training delay in milliseconds or `random`. The replay delay is independent
and defaults to zero. The viewer reports joint error at command times.
The study scores the true state at every physics step.

## Run new experiments

Each command writes to a separate directory under `results/runs/`. Use
`--output` with a new or empty directory to repeat a command. For the full
runs, `--jobs` accepts 1–5 CPU workers and defaults to one.

| Command | Work performed |
| --- | --- |
| `python -m experiments.delays pd` | Run the 61-point PD sweep from 0 to 500 ms and plot both ranges and the 70–80 ms detail. |
| `python -m experiments.delays smoke` | Check the accelerated gradients against PyTorch and train one epoch each at 100 ms and random delays. |
| `python -m experiments.delays evaluate --jobs 2` | Retest the 65 saved policies and PD, then rebuild the comparison. |
| `python -m experiments.delays reproduce --jobs 2` | Train all 65 models from scratch and repeat the evaluation. |

The last three commands compile the MuJoCo acceleration code in a temporary
directory. They require a C11 compiler available as `cc` or via `CC`, a
shared library toolchain supporting `-fPIC` and `-shared`, and a MuJoCo wheel
with a shared library and headers. Run the smoke test first. Small numerical
differences can grow during contact or change the selected training epoch.

## Protocol

- Both encoder positions and velocities are delayed by the same amount.
  Each episode starts with an empty history filled with zeros. Target commands
  stay current. Action delay and sensor noise are disabled.
- The controller and physics update every 1 ms. The target advances 4° every
  60 ms, completing a figure-eight in 5.4 s. PD uses motor gains of 0.18 and
  0.012. Both controllers share the reference profile and torque limits.
- Each seed starts from a 32-unit tanh RNN with 150 imitation updates on PD
  at zero delay. The 13 conditions share these starting weights within that
  seed. Each then trains for 20 epochs using one clockwise and one
  counterclockwise cycle per epoch, Adam at 0.001 and 500 ms BPTT windows.
  See the [BPTT guide](rnn_bptt.md) for the loss and gradient calculation.
- The 12 specialist delays are 0, 20, 40, 60, 70, 75, 80, 100, 125, 150,
  175 and 200 ms. Random training samples an integer from 0 through 150 ms
  independently per episode. The network receives no explicit delay or phase.
- Validation uses a [+2°, −1°] initial offset and both directions. Fixed
  models validate at their own delay. Random models validate at 0, 75 and
  150 ms. We select the lowest validation score from epochs 1–20. The score
  averages normalized angle MSE over directions, adds 10 for any contact at
  that delay, then averages over validation delays.
- Frozen tests start at home, run five clockwise cycles and include the final
  60 ms hold. The 0, 60, 100 and random models run at every delay. The matched
  series uses a specialist at each delay, reusing the 0, 60 and 100 ms trials.
  This gives 285 distinct neural tests and 12 deterministic PD tests.
  Contact cases are replayed with the original PyTorch controller and MuJoCo
  simulator. The reported scores use those replays.

## Reading the figures

![Joint and tool errors, speed and torque usage](../results/reference/delays/six_metrics.png)

Tool-path RMSE uses the Euclidean distance in the Y–Z plane between the actual
tip and the pose calculated from the commanded joint angles. Final error uses
only the last time point. Individual cycle scores exclude the final hold.
Peak speed is the maximum absolute velocity across both joints. The last
panel counts time at or above 98% of either torque limit. The separate
`six_metrics_clipping` plot counts actual clipping. The tanh readout bounds
RNN torque by design.

Error bars show one sample standard deviation across the five training seeds.
Each test delay has equal weight in the overall average. These measurements
cover one simulated trajectory and do not establish a hardware stability limit.
