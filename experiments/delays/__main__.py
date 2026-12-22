"""Replay the saved study, regenerate the PD sweep, or reproduce BPTT training."""

import argparse
import json
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

from . import DELAYS, PD_DELAYS, SEEDS, save_csv


def run_seed(job):
    import torch

    from controllers.rnn import MotorRNN, save_checkpoint
    from training.bptt import imitate_pd

    from .engine import cfg, train
    from .evaluate import evaluate

    out, seed, action = job
    torch.set_num_threads(1)
    smoke = action == "smoke"
    if action != "evaluate":
        # All delay conditions within a seed share this zero-delay initialization.
        torch.manual_seed(seed)
        net = MotorRNN.from_config(cfg)
        imitate_pd(net, cfg, 150, seed)
        save_checkpoint(
            out / f"warm/s{seed}.pt", net, cfg, {"seed": seed, "imitation_delay": 0, "steps": 150}
        )
        if seed == 7:
            from .verify import verify

            verify(out)
    conditions = [100, "random"] if smoke else [*DELAYS, "random"]
    for condition in conditions:
        if action != "evaluate":
            train(out, seed, condition, epochs=1 if smoke else 20)
        evaluate(out, seed, condition, smoke)
        print(f"Finished seed {seed}, training delay {condition}", flush=True)


def run(args):
    out = args.output
    if args.action == "report":
        from .report import report, restore

        restore(out)
        report(out, reference=True)
        return
    if args.action == "pd":
        from .evaluate import pd_trial
        from .pd_figures import plot_pd

        if args.jobs == 1:
            rows = [pd_trial(delay) for delay in PD_DELAYS]
        else:
            with ProcessPoolExecutor(max_workers=args.jobs) as pool:
                rows = list(pool.map(pd_trial, PD_DELAYS))
        save_csv(out / "pd_sweep.csv", rows)
        plot_pd(out)
        return

    import torch

    from .evaluate import pd_trial

    torch.set_num_threads(1)
    if args.action == "evaluate":
        from .report import restore

        restore(out, models_only=True)
    (out / "trials").mkdir()
    smoke = args.action == "smoke"
    baseline = [pd_trial(d) for d in ([100] if smoke else DELAYS)]
    (out / "trials/pd.json").write_text(json.dumps(baseline, indent=2))
    jobs = [(out, seed, args.action) for seed in ([7] if smoke else SEEDS)]
    if args.jobs == 1 or smoke:
        for job in jobs:
            run_seed(job)
    else:
        with ProcessPoolExecutor(max_workers=args.jobs) as pool:
            list(pool.map(run_seed, jobs))
    if smoke:
        cases = [
            json.loads((out / f"trials/s7_{condition}.json").read_text())[0]
            for condition in [100, "random"]
        ]
        if not all(r["steps"] == 27060 and r["delay_ms"] == 100 for r in cases):
            raise RuntimeError("Unexpected smoke-test conditions")
        print("Verified one epoch each of fixed and random training and five-cycle evaluation.")
    else:
        from .report import report

        report(out)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "action",
        choices=["report", "smoke", "evaluate", "reproduce", "pd"],
        help="report restores saved data, smoke tests training, evaluate reruns frozen tests, reproduce retrains, pd sweeps 0–500 ms",
    )
    parser.add_argument("--output", type=Path, help="New or empty output directory")
    parser.add_argument(
        "--jobs",
        type=int,
        choices=range(1, 6),
        default=1,
        help="Parallel workers for full training or evaluation",
    )
    args = parser.parse_args()
    args.output = args.output or Path("results/runs") / ("delays_" + args.action)
    if args.output.exists() and (not args.output.is_dir() or any(args.output.iterdir())):
        parser.error("Choose a new or empty --output to preserve previous runs.")
    args.output.mkdir(parents=True, exist_ok=True)
    run(args)
    print(f"Saved {args.output}")


if __name__ == "__main__":
    main()
