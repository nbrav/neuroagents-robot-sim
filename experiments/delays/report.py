"""Restore the recorded study and recompute all statistics from unique trials."""

import csv
import hashlib
import json
import shutil
from zipfile import ZipFile

import numpy as np

from . import DELAYS, REFERENCE, SEEDS, save_csv


def restore(out, models_only=False):
    source = REFERENCE / "study.zip"
    if (
        hashlib.sha256(source.read_bytes()).hexdigest()
        != "1a9d1a7310ac32eb9dd56143bfd15c1b0fd8c6e90af4dc014a6609d1f4105868"
    ):
        raise ValueError("Unexpected study archive checksum")
    with ZipFile(source) as archive:
        files = [
            name for name in archive.namelist() if not models_only or name.startswith("models/")
        ]
        archive.extractall(out, files)


def summarize(out):
    directory = out / "trials"
    pd = json.loads((directory / "pd.json").read_text())
    if [r["delay_ms"] for r in pd] != DELAYS:
        raise ValueError("Expected one PD run per study delay")
    labels = ["PD", "RNN-0", "RNN-60", "RNN-100", "RNN-Random", "RNN-Matched"]
    metrics = [k for k in pd[0] if k not in ("delay_ms", "steps")]
    records = {}
    checkpoints = []
    n_replayed = 0
    for seed in SEEDS:
        for train in [*DELAYS, "random"]:
            p = out / f"models/s{seed}/{train}"
            meta = json.loads((p / "history.json").read_text())
            losses = [entry["val"] for entry in meta["epochs_completed"]]
            if (
                meta["seed"] != seed
                or meta["training_delay"] != train
                or len(losses) != 20
                or meta["selected_epoch"] != 1 + np.argmin(losses)
                or meta["best_score"] != min(losses)
            ):
                raise ValueError(f"Invalid validation history in {p}")
            if hashlib.sha256((p / "best.pt").read_bytes()).hexdigest() != meta["sha256"]:
                raise ValueError(f"Checkpoint checksum mismatch in {p}")
            checkpoints.append(
                {
                    "seed": seed,
                    "trained_ms": train,
                    "selected_epoch": meta["selected_epoch"],
                    "score": meta["best_score"],
                    "sha256": meta["sha256"],
                }
            )
            path = directory / f"s{seed}_{train}.json"
            trials = json.loads(path.read_text())
            expected = DELAYS if train in (0, 60, 100, "random") else [train]
            if [row["delay_ms"] for row in trials] != expected:
                raise ValueError(f"Missing or duplicate test delays in {path}")
            for row in trials:
                d = row["delay_ms"]
                # Contact trajectories can diverge after tiny rounding differences.
                if row["contact_steps"] > 0:
                    replay = out / f"contact_replays/s{seed}_{train}_{d}.json"
                    row = json.loads(replay.read_text())
                    n_replayed += 1
                if (
                    row["sha256"] != meta["sha256"]
                    or row["seed"] != seed
                    or row["train"] != train
                    or row["delay_ms"] != d
                    or row["epoch"] != meta["selected_epoch"]
                    or row["steps"] != 27060
                    or not np.isfinite([row[k] for k in metrics]).all()
                ):
                    raise ValueError(
                        f"Invalid trial for seed {seed}, training {train}, test {d} ms"
                    )
                records[seed, train, d] = row
    save_csv(out / "checkpoints.csv", checkpoints)
    rows = []
    stats = []
    for label in labels:
        for d in DELAYS:
            train = {
                "PD": None,
                "RNN-0": 0,
                "RNN-60": 60,
                "RNN-100": 100,
                "RNN-Random": "random",
                "RNN-Matched": d,
            }[label]
            group = (
                [r for r in pd if r["delay_ms"] == d]
                if train is None
                else [records[i, train, d] for i in SEEDS]
            )
            for r in group:
                rows.append(
                    dict(
                        controller=label,
                        delay_ms=d,
                        seed=r.get("seed", ""),
                        train_ms=r.get("train", ""),
                        epoch=r.get("epoch", ""),
                        checkpoint_sha256=r.get("sha256", ""),
                        steps=r["steps"],
                        **{k: r[k] for k in metrics},
                    )
                )
            rec = {
                "controller": label,
                "delay_ms": d,
                "n": len(group),
                "runs_with_contact": sum(r["contact_steps"] > 0 for r in group),
            }
            for k in metrics:
                a = np.array([r[k] for r in group])
                rec[k + "_mean"] = float(np.mean(a))
                rec[k + "_sd"] = float(np.std(a, ddof=1)) if len(a) > 1 else ""
            stats.append(rec)
    save_csv(out / "by_seed.csv", rows)
    save_csv(out / "summary.csv", stats)
    print(
        "Verified",
        len(checkpoints),
        "models",
        len(records),
        "unique neural tests,",
        n_replayed,
        "contact replays",
    )


def results_table(p):
    with (p / "summary.csv").open() as f:
        rows = list(csv.DictReader(f))
    with (p / "by_seed.csv").open() as f:
        seeds = list(csv.DictReader(f))
    labels = list(dict.fromkeys(r["controller"] for r in rows))
    delays = list(dict.fromkeys(int(r["delay_ms"]) for r in rows))
    metric = "tip_yz_rmse_mm"

    def cell(r):
        avg = float(r[metric + "_mean"])
        sd = r[metric + "_sd"]
        return f"{avg:.1f} ± {float(sd):.1f}" if sd else f"{avg:.1f}"

    lines = [
        "# Tool-path tracking across feedback delays",
        "",
        "Mean Y–Z trajectory RMSE in millimetres, with ±1 sample standard deviation across five training seeds. Lower is better. The PD run is deterministic. Bold marks the lowest observed mean at a given delay.",
        "",
        "| Delay (ms) | " + " | ".join(labels) + " |",
        "|---:|" + "---:|" * len(labels),
    ]
    for d in delays:
        a = [r for r in rows if int(r["delay_ms"]) == d]
        lo = min(float(r[metric + "_mean"]) for r in a)
        cells = ["**" + cell(r) + "**" if float(r[metric + "_mean"]) == lo else cell(r) for r in a]
        lines.append("| " + str(d) + " | " + " | ".join(cells) + " |")
    lines += [
        "",
        "## Across the 12 tested delays",
        "",
        "Each delay has equal weight. For each RNN strategy, the 12 RMSE values were averaged within each seed, then summarized across seeds. The tested delays are unevenly spaced.",
        "",
        "| Controller | Mean path RMSE (mm) | Runs with contact |",
        "|---|---:|---:|",
    ]
    for label in labels:
        a = [r for r in seeds if r["controller"] == label]
        means = [
            np.mean([float(r[metric]) for r in a if r["seed"] == seed])
            for seed in sorted({r["seed"] for r in a})
        ]
        ss = f"{np.mean(means):.1f}" + (f" ± {np.std(means, ddof=1):.1f}" if len(means) > 1 else "")
        lines.append(
            f"| {label} | {ss} | {sum(int(r['contact_steps']) > 0 for r in a)} / {len(a)} |"
        )
    lines += [
        "",
        "Matched uses a different network for each test delay. Its 0, 60 and 100 ms cells share the same runs as the corresponding fixed-delay controllers. Random was trained at delays sampled from 0–150 ms. Its 175 and 200 ms tests are outside that range.",
        "",
        "A contact means at least one simulated contact during a run. Error bars describe training variation under fixed simulation conditions. The comparison does not establish a hardware stability limit or statistical significance.",
    ]
    (p / "results.md").write_text("\n".join(lines) + "\n", encoding="utf-8")


def report(out, reference=False):
    from .figures import plot

    summarize(out)
    results_table(out)
    if reference:
        from .pd_figures import plot_pd

        shutil.copyfile(REFERENCE / "pd_sweep.csv", out / "pd_sweep.csv")
        plot_pd(out)
    plot(out)
