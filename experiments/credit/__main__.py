"""Restore the paired study or train and evaluate E-prop against archived BPTT."""

import argparse
import hashlib
import os
import subprocess
import sys
from pathlib import Path
from zipfile import ZipFile

from experiments.delays import REFERENCE

from .study import collect, prepare


def launch(*args):
    subprocess.run(
        [sys.executable, "-m", "experiments.credit." + args[0], *map(str, args[1:])], check=True
    )


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("action", choices=["report", "reproduce"])
    p.add_argument("--output", type=Path)
    p.add_argument("--jobs", type=int, choices=range(1, 6), default=1)
    args = p.parse_args()
    out = args.output or Path("results/runs") / ("credit_" + args.action)
    if out.exists() and (not out.is_dir() or any(out.iterdir())):
        p.error("Choose a new or empty output directory")
    out.mkdir(parents=True, exist_ok=True)
    prepare(out)
    if args.action == "report":
        src = REFERENCE.parent / "credit" / "paired.zip"
        if (
            hashlib.sha256(src.read_bytes()).hexdigest()
            != "d17fd05c7598803bc3128152adbd530bd9374c0583d403601c6e11d4fe030862"
        ):
            raise ValueError("Unexpected paired study archive checksum")
        with ZipFile(src) as archive:
            archive.extractall(out)
    else:
        for var in ["OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "VECLIB_MAXIMUM_THREADS"]:
            os.environ[var] = "1"
        launch("train", out, "--jobs", args.jobs)
        launch("replay_check", out)
        for method in ["pd", "bptt", "eprop"]:
            launch("test", out, method)
        launch("profile", out)
    collect(out)
    launch("figures", out)
    print("Saved", out)


if __name__ == "__main__":
    main()
