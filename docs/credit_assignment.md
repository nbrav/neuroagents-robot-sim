# Learning to control the arm with delayed feedback

How much tracking accuracy does a local learning rule retain when the controller
gets old joint measurements? We tested two ways to train the same 32-unit tanh
RNN on the detailed two-axis MuJoCo arm. Both produce bounded motor torques.
These results apply to the simulated figure-eight task. Hardware validation is pending.

[Six figures (PDF)](../results/reference/credit/comparison.pdf) ·
[By test delay (CSV)](../results/reference/credit/summary.csv) ·
[Across delays (CSV)](../results/reference/credit/overall.csv)

![Tool-path error by feedback delay for PD and both RNN learning rules](../results/reference/credit/02_tracking_preview.png)

## What changed with delay training?

The table shows Y–Z tool-path RMSE in mm. Lower is better. We averaged the
12 test delays equally within each seed, then calculated the mean and sample
standard deviation across five seeds. PD is deterministic and averaged **128.9 mm**
with simulated contact in 7 of 12 trials.

| Training delay | BPTT (mm) | Rate E-prop (mm) | Trials with contact out of 60, BPTT / E-prop |
| --- | ---: | ---: | ---: |
| 0 ms | 107.8 ± 12.1 | 174.1 ± 10.5 | 19 / 47 |
| 60 ms | 87.9 ± 12.7 | 107.7 ± 11.6 | 12 / 16 |
| 100 ms | 70.5 ± 7.5 | 94.4 ± 8.7 | 4 / 4 |
| Random 0–150 ms | 69.1 ± 9.8 | 95.1 ± 8.8 | 0 / 3 |
| Matched to each test delay | 58.6 ± 5.6 | 84.4 ± 7.8 | 0 / 0 |

- BPTT had lower mean error in all five regimes. Matched training uses 12
  specialist networks per seed and assumes the delay is known when choosing a model.
  For one network across the sweep, random-delay BPTT had the lowest mean error.
- At 100 ms, matched BPTT and E-prop had similar arm RMSE (7.47° and 7.72°).
  Base RMSE differed more (19.46° and 31.41°), as did mean base lag (309 and
  457 ms). Both substantially reduced fast arm oscillations relative to PD.
- Validation selected a median epoch of 16 for BPTT and 5 for E-prop across
  the 65 models per method. Several E-prop training curves deteriorated after
  early improvement. A selected checkpoint can conceal that instability.

## Paired design

We reused the [delay study](delay_study.md#protocol) BPTT checkpoints and
replayed both methods and PD for the expanded metrics.

- Seeds 7–11 share exactly the same initial weights between methods after 150
  PD imitation updates at zero delay. Each model trains for 20 epochs with one
  clockwise and one counterclockwise cycle per epoch. Adam updates weights every
  500 steps and at the shorter final window. Learning rate is 0.001.
- Physics and control run at 1 kHz. Both joint position and velocity are delayed.
  Current targets advance every 60 ms with a period of 5.4 s. There is no
  explicit delay or phase input. Both learners use the **current simulated
  tracking error during training**. Frozen controllers receive only the current
  reference and delayed feedback. Sensor noise and action delay are off.
- Test delays are 0, 20, 40, 60, 70, 75, 80, 100, 125, 150, 175 and 200 ms.
  Each method trains one specialist per delay plus one random-delay model per
  seed. Random training draws the same integer delay per episode for each
  paired run. Validation uses a perturbed initial pose, both directions and a
  contact penalty. We keep the lowest validation score across all 20 epochs.
- Each test starts at home and runs five clockwise cycles plus a 60 ms hold.
  The 0, 60, 100 and random models run across all delays. Matched results reuse
  the three overlapping fixed trials. This gives 285 distinct trials per
  learning rule plus 12 for PD. We replay neural contact cases with PyTorch
  and MuJoCo to limit numerical sensitivity. Contacts remain in the scores.

## How the learning rules differ

[BPTT](rnn_bptt.md) differentiates through the recurrent network and local
MuJoCo transition derivatives inside each window. The [rate E-prop implementation](../experiments/delays/eligibility.h)
adapts the eligibility-trace idea from [Bellec et al. (2020)](https://pmc.ncbi.nlm.nih.gov/articles/PMC7367848/)
to a continuous tanh network with a custom motor teaching signal.

For each incoming weight, a cell multiplies the tanh derivative by the sum of
the presynaptic activity and its self-weight times the previous trace.
The readout weights and output tanh derivatives project these traces into
the two torque outputs. A 50 ms low-pass filter and the inverse PD proportional
gain approximate how a motor action changes joint angle. The current signed
tracking error weights these filtered traces. Both learners include torque and
torque-change penalties. Hidden state and feedback history carry across windows.
Eligibility traces reset at each update.

This is a rate-based approximation with symmetric feedback. It omits
cross-cell backward paths and simulator derivatives. The 50 ms filter is a
modeling choice. The study does not test spiking neurons or fully delayed
online learning on the physical arm.

## Reading the six figures

1. **Learning** shows individual seeds and medians. The validation RMSE plot
   excludes the contact penalty used in checkpoint selection.
2. **Tracking** uses the RMS of the Euclidean Y–Z tip distance to the commanded
   pose over all 27,060 physics steps. Final distance is a separate metric.
3. **Motion** shows a Hann-windowed joint velocity power spectrum, angular
   RMS above 5 Hz, RMS jerk from the second difference of velocity, and
   integrated squared motor torque. The 5 Hz cutoff is a diagnostic choice.
   Squared torque is an effort proxy. It does not measure electrical energy.
4. **Timing** uses circular cross-correlation within ±¼ of each joint's period
   and Fourier phase at the command frequency (base 1/5.4 Hz, arm 2/5.4 Hz).
   Positive values mean the joint trails the target. Weak or distorted motion
   can bias lag estimates. Timing, spectra and jerk use cycles 2–5.
5. **Training cost** uses fresh single-thread processes for five paired 100 ms
   retrains. Mean CPU time for training rollouts and updates was 29.6 ± 3.4 s
   for BPTT and 6.9 ± 1.5 s for E-prop. This includes the cost of simulator
   derivatives for BPTT. Elapsed time includes validation and saving but
   excludes compilation and PD imitation. Concurrent load can affect timing.
   Native learning buffers used 140.9 and 51.3 KiB respectively. Both retain
   a shared state log. Peak process memory was similar (242 and 235 MiB).
6. **Joints** shows joint RMSE, maximum and final tool error, peak speed and
   contact time with matched training. Contact means any MuJoCo contact.

## Rebuild, replay or retrain

From the project root in an activated Python 3.11 environment, run

```bash
python -m pip install -r requirements-training.txt
python -m experiments.credit report
```

The report verifies the archives and restores all 130 selected networks.
It writes the six plots, per-trial scores, training histories, per-seed
averages, profiles and summaries under `results/runs/credit_report/`.
Use a fresh `--output` directory to repeat it. No compiler is needed for reports.

Compare the same seed and delay in the viewer with

```bash
mjpython run_replica.py --controller rnn --checkpoint results/runs/credit_report/bptt/models/s7/100/best.pt --feedback-delay-ms 100 --run-label BPTT
mjpython run_replica.py --controller rnn --checkpoint results/runs/credit_report/eprop/models/s7/100/best.pt --feedback-delay-ms 100 --run-label E-prop
```

Use `python` with `--headless` for terminal-only runs. Viewer statistics use
command times. The experiment scores every physics step.

To repeat the experiment using the original BPTT reference, run

```bash
python -m experiments.credit reproduce --jobs 5
```

This checks the BPTT derivatives and E-prop updates, retrains all 65 E-prop
networks, verifies replay and lag, evaluates all 582 trials and profiles both
methods at 100 ms. It uses the [accelerated training requirements](delay_study.md#run-new-experiments)
and the Python `resource` module for peak memory. Use fewer workers to reduce
load. The archived report includes the plotted spectrum bins at 100 ms and
full-band metrics for every trial. Reproduction also saves full spectra for
0, 75, 100 and 200 ms. Small numerical changes can affect contacts and selection.
