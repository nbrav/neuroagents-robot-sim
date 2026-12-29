"""Matched training profiles at 100 ms in fresh, single-thread CPU processes."""

import argparse
import ctypes
import json
import resource
import subprocess
import sys
import time
from pathlib import Path

from experiments.delays import SEEDS


def profile(root, method, seed):
    from experiments.delays.engine import _library, path, train

    lib = _library()
    lib.workspace_bytes.argtypes = [ctypes.c_int, ctypes.c_int]
    lib.workspace_bytes.restype = ctypes.c_size_t
    for direction in ["CW", "CCW"]:
        path(direction, 1)
    run = root / "profile" / method
    warm = run / "warm" / f"s{seed}.pt"
    warm.parent.mkdir(exist_ok=True, parents=True)
    warm.write_bytes((root / "bptt" / "warm" / warm.name).read_bytes())
    tic = time.perf_counter()
    train(run, seed, 100, 20, eprop=method == "eprop", profile=True)
    elapsed = time.perf_counter() - tic
    rss = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss

    def history(where):
        return json.loads((where / f"models/s{seed}/100/history.json").read_text())[
            "epochs_completed"
        ]

    logs = history(run)
    ref = history(root / method)
    deviation = max(abs(a["val"] - b["val"]) for a, b in zip(logs, ref))
    result = dict(
        method=method,
        seed=seed,
        delay_ms=100,
        epochs=len(logs),
        wall_s=elapsed,
        training_cpu_s=sum(r["train_cpu_s"] for r in logs),
        training_wall_s=sum(r["train_wall_s"] for r in logs),
        peak_rss_mib=rss / (1024**2 if sys.platform == "darwin" else 1024),
        workspace_bytes=lib.workspace_bytes(2 if method == "eprop" else 1, 500),
        max_validation_difference=deviation,
        validation_nrmse=[r["validation_nrmse"] for r in logs],
    )
    (run / f"s{seed}.json").write_text(json.dumps(result, indent=2))
    print("Profile", method, seed, elapsed, rss, deviation, flush=True)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("root", type=Path)
    p.add_argument("--method")
    p.add_argument("--seed", type=int)
    a = p.parse_args()
    if a.method:
        profile(a.root, a.method, a.seed)
    else:
        for i, seed in enumerate(SEEDS):
            for method in ["bptt", "eprop"] if i % 2 == 0 else ["eprop", "bptt"]:
                if not (a.root / "profile" / method / f"s{seed}.json").exists():
                    subprocess.run(
                        [
                            sys.executable,
                            "-m",
                            "experiments.credit.profile",
                            str(a.root),
                            "--method",
                            method,
                            "--seed",
                            str(seed),
                        ],
                        check=True,
                    )
