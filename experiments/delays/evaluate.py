"""Score PD and frozen policies at every physics step, including the final hold."""

import hashlib
import json
from functools import lru_cache

import mujoco
import numpy as np

from controllers.rnn import RNNController, load_checkpoint
from simulation.replica import ReplicaExperiment
from training.task import task_config

from . import DELAYS
from .engine import cfg, e, frozen, path


@lru_cache(None)
def ideal():
    _, c = path("CW", 5)
    goal = mujoco.MjData(e.m)
    yz = []
    for angles in c[::60]:
        goal.qpos[:] = angles / 3
        mujoco.mj_forward(e.m, goal)
        yz.append(goal.site("tool_tip").xpos[1:].copy())
    return np.repeat(yz, 60, axis=0)


def native(model, d):
    config = task_config(cfg, cycles=5)
    config["delays"]["obs_delay_ms"] = d
    sim = ReplicaExperiment(config, controller=RNNController(model) if model is not None else None)
    assert sim.obs_delay_steps == sim.velocity_delay_steps == d
    data = np.zeros((sim.total_steps, 41))
    tip = sim.d.site("tool_tip").xpos
    for k in range(sim.total_steps):
        data[k, 40] = sim.d.ncon > 0
        sim.step()
        data[k, :2] = sim.d.qpos
        data[k, 2:4] = sim.d.qvel
        data[k, 36:38] = sim.d.ctrl
        data[k, 38:40] = tip[1:]
    return data, sim.saturated_steps


def measure(s, sat=0):
    _, cmd = path("CW", 5)
    diff = np.rad2deg(s[:, :2] - cmd / 3)
    err = (s[:, 38:40] - ideal()) * 1000
    pos2 = np.sum(err**2, axis=1)
    base, arm = np.sqrt(np.mean(diff**2, axis=0))
    peak = np.max(np.abs(np.rad2deg(s[:, 2:4])), axis=0)
    u = s[:, 36:38] / e.limit
    assert np.isfinite(s).all() and np.max(abs(u)) <= 1.00000001 and len(s) == 27060
    res = {
        "base_rmse_deg": base,
        "arm_rmse_deg": arm,
        "tip_yz_rmse_mm": np.sqrt(np.mean(pos2)),
        "tip_yz_final_mm": np.sqrt(pos2[-1]),
        "final_y_error_mm": err[-1, 0],
        "final_z_error_mm": err[-1, 1],
        "peak_base_deg_s": peak[0],
        "peak_arm_deg_s": peak[1],
        "peak_joint_deg_s": max(peak),
        "saturated_pct": 100 * sat / len(s),
        "near_limit_pct": 100 * np.mean(np.max(np.abs(u), axis=1) >= 0.98),
        "contact_steps": int(sum(s[:, 40])),
        "contact_pct": 100 * np.mean(s[:, 40]),
        "steps": len(s),
        "normalized_mse": np.mean((diff / [60, 20]) ** 2),
    }
    res.update(
        {
            f"cycle_{i + 1}_tip_rmse_mm": value
            for i, value in enumerate(np.sqrt(pos2[:27000].reshape(5, 5400).mean(axis=1)))
        }
    )
    return res


def pd_trial(d):
    s, sat = native(None, d)
    return dict(delay_ms=d, **measure(s, sat))


def evaluate(out, seed, train, smoke=False):
    loc = out / f"models/s{seed}/{train}"
    meta = json.loads((loc / "history.json").read_text())
    model, ck = load_checkpoint(loc / "best.pt", cfg)
    if (
        ck["training"]["seed"] != seed
        or ck["training"]["training_delay"] != train
        or hashlib.sha256((loc / "best.pt").read_bytes()).hexdigest() != meta["sha256"]
    ):
        raise ValueError(f"Mismatched checkpoint in {loc}")
    tests = [100] if smoke else DELAYS if train in (0, 60, 100, "random") else [train]
    rows = []
    for d in tests:
        state, _ = frozen(model, d)
        row = dict(
            seed=seed,
            train=train,
            delay_ms=d,
            epoch=meta["selected_epoch"],
            sha256=meta["sha256"],
            **measure(state),
        )
        rows.append(row)
        # Re-evaluate sensitive contact trajectories in the original simulator.
        if row["contact_steps"]:
            replay = out / f"contact_replays/s{seed}_{train}_{d}.json"
            replay.parent.mkdir(exist_ok=True)
            data, sat = native(model, d)
            replay.write_text(json.dumps({**row, **measure(data, sat)}, indent=2))
    (out / f"trials/s{seed}_{train}.json").write_text(json.dumps(rows, indent=2))
