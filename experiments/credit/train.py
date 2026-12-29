"""Train one paired E-prop study using the archived initializations."""

import argparse
import subprocess
import sys
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

from experiments.delays import DELAYS, SEEDS
from experiments.delays.engine import train

from .check import check


def worker(job):
    out, seed = job
    for d in [*DELAYS, "random"]:
        if (out / f"models/s{seed}/{d}/history.json").is_file():
            continue
        train(out, seed, d, epochs=20, eprop=True)
        print("Done", seed, d, flush=True)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("root", type=Path)
    p.add_argument("--jobs", type=int, default=1)
    p.add_argument("--seed-worker", type=int, help=argparse.SUPPRESS)
    args = p.parse_args()
    out = args.root / "eprop"
    if args.seed_worker is not None:
        worker((out, args.seed_worker))
    else:
        check(out)

        def launch(seed):
            subprocess.run(
                [
                    sys.executable,
                    "-m",
                    "experiments.credit.train",
                    str(args.root),
                    "--seed-worker",
                    str(seed),
                ],
                check=True,
            )

        with ThreadPoolExecutor(max_workers=args.jobs) as pool:
            list(pool.map(launch, SEEDS))
