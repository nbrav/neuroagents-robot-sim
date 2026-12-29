"""Frozen delay sweep with joint, tool, temporal, effort and spectral diagnostics."""

import argparse
import hashlib
import json
import time
from pathlib import Path

import mujoco
import numpy as np
import torch

from controllers.rnn import load_checkpoint
from experiments.delays import DELAYS, SEEDS
from experiments.delays.engine import cfg, e, frozen, path
from experiments.delays.evaluate import ideal, measure, native


def torch_replay(model, d):
    """Replay sensitive trajectories with the original PyTorch equations and MuJoCo."""
    r, c = path("CW", 5)
    data = mujoco.MjData(e.m)
    mujoco.mj_forward(e.m, data)
    s = np.zeros((len(c), 41))
    obs = np.zeros((len(c) + d, 6))
    obs[: len(c), :2] = r / model.angle_scale.numpy()
    inputs = torch.from_numpy(obs)
    scales = np.r_[model.angle_scale.numpy(), model.speed_scale.numpy()]
    tip = data.site("tool_tip").xpos
    hidden = model.initial_hidden()
    wi, bi, wh, wo, bo = list(model.parameters())
    linear = torch.nn.functional.linear
    with torch.no_grad():
        for k in range(len(c)):
            obs[k + d, 2:4] = data.qpos
            obs[k + d, 4:] = data.qvel
            obs[k + d, 2:] *= 3
            obs[k + d, 2:] /= scales
            hidden = torch.tanh(linear(inputs[k], wi, bi) + linear(hidden, wh))
            data.ctrl[:] = (model.torque_limit * torch.tanh(linear(hidden, wo, bo))).numpy()
            s[k, 40] = data.ncon > 0
            mujoco.mj_step(e.m, data)
            mujoco.mj_forward(e.m, data)
            s[k, :2] = data.qpos
            s[k, 2:4] = data.qvel
            s[k, 36:38] = data.ctrl
            s[k, 38:40] = tip[1:]
    return s


def extra(s):
    _, cmd = path("CW", 5)
    errors = np.rad2deg(s[:, :2] - cmd / 3)
    dist = np.linalg.norm((s[:, 38:40] - ideal()) * 1000, axis=1)
    result = dict(max_tip_mm=dist.max(), integral_torque_sq=0.001 * np.sum(s[:, 36:38] ** 2))
    # Four complete cycles, excluding startup and the final hold.
    window = slice(5400, 27000)
    v = s[window, 2:4]
    q = s[window, :2]
    target = cmd[window] / 3
    n = len(v)
    freq = np.fft.rfftfreq(n, 0.001)
    win = np.hanning(n)
    vf = np.fft.rfft((v - v.mean(axis=0)) * win[:, None], axis=0)
    psd = abs(vf) ** 2 / (1000 * (win @ win))
    psd[1:-1] *= 2
    hf = freq > 5
    jerk = np.diff(v, n=2, axis=0) * 1e6
    for j, key in enumerate(["base", "arm"]):
        bin_index = 4 * (j + 1)
        qf = np.fft.rfft(q[:, j])
        cf = np.fft.rfft(target[:, j])
        phase = np.angle(cf[bin_index] * qf[bin_index].conjugate())
        corr = np.fft.irfft(qf * cf.conj(), n=n)
        radius = n // (4 * bin_index)
        lags = np.arange(-radius, radius + 1)
        lag = int(lags[np.argmax(corr[lags % n])])
        fields = dict(
            max_error_deg=np.max(abs(errors[:, j])),
            lag_ms=lag,
            phase_deg=np.rad2deg(phase),
            fundamental_gain=abs(qf[bin_index] / cf[bin_index]),
            high_freq_power_rad2_s2=psd[hf, j].sum() * 1000 / n,
            oscillation_rms_deg=np.rad2deg(
                np.sqrt(np.sum(psd[hf, j] / (2 * np.pi * freq[hf]) ** 2) * 1000 / n)
            ),
            jerk_rms_rad_s3=np.sqrt(np.mean(jerk[:, j] ** 2)),
        )
        result.update({key + "_" + k: value for k, value in fields.items()})
    return result, psd


def trial(root, method, seed, train, d, model):
    dest = root / "trials" / f"{method}_{seed}_{train}_{d}.json"
    if dest.exists():
        return
    sat = 0
    if model is None:
        s, sat = native(None, d)
    else:
        s, _ = frozen(model, d)
        if np.any(s[:, 40]):
            s = torch_replay(model, d)
    scores = measure(s, sat)
    other, spectrum = extra(s)
    row = dict(method=method, seed=seed, train_ms=train, delay_ms=d, **scores, **other)
    if d in [0, 75, 100, 200]:
        np.savez_compressed(dest.with_suffix(".npz"), psd=spectrum)
    dest.write_text(json.dumps(row, indent=2, allow_nan=False))
    print(method, seed, train, d, round(row["tip_yz_rmse_mm"], 2), row["contact_steps"], flush=True)


def run(root, method, seeds, wait):
    (root / "trials").mkdir(exist_ok=True, parents=True)
    if method == "pd":
        for d in DELAYS:
            trial(root, method, 0, "pd", d, None)
        return
    pending = [
        (seed, d)
        for d in [0, 60, 100, "random", *[x for x in DELAYS if x not in (0, 60, 100)]]
        for seed in seeds
    ]
    while pending:
        for seed, train in pending[:]:
            p = root / method / f"models/s{seed}/{train}"
            if not (p / "history.json").exists():
                continue
            meta = json.loads((p / "history.json").read_text())
            model, ck = load_checkpoint(p / "best.pt", cfg)
            assert hashlib.sha256((p / "best.pt").read_bytes()).hexdigest() == meta["sha256"]
            assert ck["training"]["seed"] == seed and ck["training"]["training_delay"] == train
            assert ("E-prop" in ck["training"]["algorithm"]) == (method == "eprop")
            for d in DELAYS if train in (0, 60, 100, "random") else [train]:
                trial(root, method, seed, train, d, model)
            pending.remove((seed, train))
        if pending and not wait:
            raise RuntimeError(f"Missing models {pending}")
        if pending:
            time.sleep(5)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("root", type=Path)
    p.add_argument("method", choices=["pd", "bptt", "eprop"])
    p.add_argument("--seeds", type=int, nargs="+", default=SEEDS)
    p.add_argument("--wait", action="store_true")
    a = p.parse_args()
    run(a.root, a.method, a.seeds, a.wait)
