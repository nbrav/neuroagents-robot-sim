"""Prepare and summarize the paired BPTT / E-prop experiment."""

import csv
import hashlib
import json
import shutil

import numpy as np

from experiments.delays import DELAYS, REFERENCE, SEEDS, save_csv
from experiments.delays.report import restore

METHODS = ["bptt", "eprop"]
REGIMES = ["0", "60", "100", "random", "matched"]
LABELS = ["0 ms", "60 ms", "100 ms", "Random 0–150 ms", "Matched"]


def prepare(root):
    if not (root / "bptt").exists():
        restore(root / "bptt")
    shutil.copytree(root / "bptt/warm", root / "eprop/warm", dirs_exist_ok=True)


def table(p):
    with p.open(newline="") as f:
        return list(csv.DictReader(f))


def read(p):
    return json.loads(p.read_text())


def histories(root):
    logs = []
    checkpoints = []
    profiles = []
    for seed in SEEDS:
        for m in METHODS:
            profile = read(root / f"profile/{m}/s{seed}.json")
            nrmse = profile.pop("validation_nrmse")
            assert profile["epochs"] == 20 and len(nrmse) == 20
            profiles.append(profile)
            for train in [*DELAYS, "random"]:
                p = root / f"{m}/models/s{seed}/{train}"
                meta = read(p / "history.json")
                assert meta["seed"] == seed and meta["training_delay"] == train
                assert meta["sha256"] == hashlib.sha256((p / "best.pt").read_bytes()).hexdigest()
                seq = meta["epochs_completed"]
                assert (
                    len(seq) == 20
                    and meta["selected_epoch"] == np.argmin([l["val"] for l in seq]) + 1
                )
                assert meta["best_score"] == min(l["val"] for l in seq)
                schedule = (
                    np.random.default_rng(1000 + seed).integers(0, 151, (20, 2))
                    if train == "random"
                    else np.full((20, 2), train)
                )
                assert np.array_equal(schedule, [l["train_ms"] for l in seq])
                checkpoints.append(
                    dict(
                        method=m,
                        seed=seed,
                        train_ms=train,
                        selected_epoch=meta["selected_epoch"],
                        validation_score=meta["best_score"],
                        sha256=meta["sha256"],
                    )
                )
                for idx, state in enumerate(seq):
                    logs.append(
                        dict(
                            method=m,
                            seed=seed,
                            train_ms=train,
                            epoch=idx + 1,
                            delay_cw=state["train_ms"][0],
                            delay_ccw=state["train_ms"][1],
                            train_loss=np.mean(state["loss"]),
                            validation_score=state["val"],
                            validation_nrmse=nrmse[idx] if train == 100 else "",
                        )
                    )
    save_csv(root / "learning.csv", logs)
    save_csv(root / "checkpoints.csv", checkpoints)
    save_csv(root / "profile.csv", profiles)
    return checkpoints


def collect(root):
    histories(root)
    unique = {}
    for p in sorted((root / "trials").glob("*.json")):
        r = read(p)
        key = (r["method"], r["seed"], r["train_ms"], r["delay_ms"])
        assert key not in unique and r["steps"] == 27060
        unique[key] = r
    assert len(unique) == 582, len(unique)
    metrics = list(next(iter(unique.values())))[4:]
    assert all(np.isfinite([r[k] for k in metrics]).all() for r in unique.values())
    save_csv(root / "unique_trials.csv", list(unique.values()))
    # Check scores against the original study (including the sensitive replays).
    residuals = []
    for r in table(REFERENCE / "by_seed.csv"):
        method = "pd" if r["controller"] == "PD" else "bptt"
        t = r["train_ms"] or "pd"
        row = unique[method, int(r["seed"] or 0), int(t) if t.isdigit() else t, int(r["delay_ms"])]
        for k in [
            "base_rmse_deg",
            "arm_rmse_deg",
            "tip_yz_rmse_mm",
            "tip_yz_final_mm",
            "peak_joint_deg_s",
            "contact_steps",
        ]:
            residuals.append((abs(row[k] - float(r[k])), k))
    print("Largest absolute baseline difference", max(residuals))
    groups = [("pd", "pd")] + [(method, t) for t in REGIMES for method in METHODS]
    summary = []
    by_seed = []
    overall = []
    for m, regime in groups:
        ids = [0] if m == "pd" else SEEDS
        runs = []
        for d in DELAYS:
            t = d if regime == "matched" else int(regime) if regime.isnumeric() else regime
            rows = [unique[m, i, t, d] for i in ids]
            runs.extend(rows)
            a = dict(
                method=m,
                regime=regime,
                delay_ms=d,
                n=len(ids),
                contacts=sum(r["contact_steps"] > 0 for r in rows),
            )
            for k in metrics:
                values = np.array([r[k] for r in rows])
                if k.endswith("phase_deg"):
                    mean = np.angle(np.mean(np.exp(1j * np.deg2rad(values))), deg=True)
                    spread = (values - mean + 180) % 360 - 180
                else:
                    mean = values.mean()
                    spread = values - mean
                a[k + "_mean"] = mean
                a[k + "_sd"] = np.sqrt((spread**2).sum() / (len(ids) - 1)) if len(ids) > 1 else ""
            summary.append(a)
        reg = dict(
            method=m,
            regime=regime,
            n_seeds=len(ids),
            contacts=sum(r["contact_steps"] > 0 for r in runs),
            runs=len(runs),
        )
        for i in ids:
            subj = [r for r in runs if r["seed"] == i]
            by_seed.append(
                dict(
                    method=m,
                    regime=regime,
                    seed=i,
                    **{
                        k: np.mean([r[k] for r in subj])
                        for k in metrics
                        if not k.endswith("phase_deg")
                    },
                )
            )
        for k in metrics:
            if k.endswith("phase_deg"):
                continue
            scores = [r[k] for r in by_seed[-len(ids) :]]
            reg[k + "_mean"] = np.mean(scores)
            reg[k + "_sd"] = np.std(scores, ddof=1) if len(ids) > 1 else ""
        overall.append(reg)
        print(
            m,
            regime,
            round(reg["tip_yz_rmse_mm_mean"], 2),
            round(reg["tip_yz_rmse_mm_sd"] or 0, 2),
            reg["contacts"],
        )
    save_csv(root / "summary.csv", summary)
    save_csv(root / "by_seed.csv", by_seed)
    save_csv(root / "overall.csv", overall)
    # Save the plotted frequency bins (0–30 Hz). Full-band integrals use 0–500 Hz.
    freq = np.fft.rfftfreq(21600, 0.001)
    spec = {}
    for m, regime in groups:
        tag = "100" if regime == "matched" else regime
        keys = [root / f"trials/{m}_{i}_{tag}_100.npz" for i in ([0] if m == "pd" else SEEDS)]
        spec[m + "_" + regime] = np.stack(
            [np.load(path)["psd"][: np.count_nonzero(freq <= 30)] for path in keys]
        )
    np.savez_compressed(root / "spectra.npz", freq=freq[freq <= 30], **spec)
