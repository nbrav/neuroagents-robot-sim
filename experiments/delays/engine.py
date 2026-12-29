"""MuJoCo rollouts, BPTT and rate E-prop for the fixed 32-unit, 3:1 detailed replica."""

import ctypes as ct
import hashlib
import json
import os
import subprocess
import sys
import tempfile
import time
from functools import lru_cache
from pathlib import Path

import mujoco
import numpy as np
import torch

from controllers.rnn import load_checkpoint, save_checkpoint
from simulation.replica import ReplicaExperiment, load_config
from training.task import references, task_config


@lru_cache(None)
def _library():
    lib_dir = Path(mujoco.__file__).parent
    pattern = "libmujoco.*dylib" if sys.platform == "darwin" else "libmujoco.so*"
    binary = next(lib_dir.glob(pattern), None)
    if binary is None:
        raise RuntimeError(
            "The accelerated trainer requires a MuJoCo shared library and a C11 compiler. Use report for saved runs."
        )
    with tempfile.TemporaryDirectory() as tmp:
        binary_out = Path(tmp) / "recurrent.so"
        subprocess.run(
            [
                os.getenv("CC", "cc"),
                "-std=c11",
                "-O3",
                "-fPIC",
                "-shared",
                "-ffp-contract=off",
                "-I" + str(lib_dir / "include"),
                str(Path(__file__).with_name("recurrent.c")),
                str(binary),
                "-Wl,-rpath," + str(lib_dir),
                "-o",
                str(binary_out),
            ],
            check=True,
        )
        lib = ct.CDLL(str(binary_out))
    ptr = ct.c_void_p
    lib.rollout.argtypes = [ptr, ptr] + [ct.c_int] * 4 + [ptr] * 7
    lib.rollout.restype = ct.c_int
    return lib


cfg = task_config(load_config(), phase_step=4)
cfg["delays"] = {"obs_delay_ms": 0, "local_velocity": False, "act_delay_ms": 0}
e = ReplicaExperiment(cfg)
if not (
    np.all(e.signed_gears == 3)
    and not np.any(e.home)
    and e.m.site("tool_tip").id == 0
    and np.array_equal(e.qadr, [0, 1])
    and np.array_equal(e.vadr, [0, 1])
    and e.m.opt.timestep == 0.001
    and not np.any(e.noise)
    and not np.any(e.quantum)
    and e.command_steps == 60
    and e.total_steps == 5460
    and np.array_equal(e.limit, [0.2, 0.5])
    and np.allclose(e.kp, 0.18)
    and np.allclose(e.kd, 0.012)
):
    raise ValueError("Restore the detailed replica configuration before running the delay study.")


@lru_cache(None)
def path(direction, cycles):
    sim = ReplicaExperiment(task_config(cfg, direction=direction, cycles=cycles))
    r, c = references(sim)
    return r.numpy(), c.numpy()


def weights(model):
    return torch.nn.utils.parameters_to_vector(model.parameters()).detach().numpy().copy()


def setting(model):
    if [tuple(p.shape) for p in model.parameters()] != [(32, 6), (32,), (32, 32), (2, 32), (2,)]:
        raise ValueError("The native kernel requires a 32-unit MotorRNN.")
    return np.r_[model.angle_scale.numpy(), model.speed_scale.numpy(), model.torque_limit.numpy()]


def start(n, val=False):
    # C State layout: q, v, h[32], torques, Y-Z coordinates and contact flag.
    state = np.zeros((n + 1, 41))
    if val:
        state[0, :2] = np.deg2rad([2, -1])
    mujoco.mj_resetData(e.m, e.d)
    e.d.qpos[:] = state[0, :2]
    mujoco.mj_forward(e.m, e.d)
    return state


def segment(w, state, scale, r, c, delay, left, right, train):
    grad = np.zeros_like(w)
    loss = ct.c_double()
    # Validate sizes and memory layout before passing raw addresses to C.
    n = len(r)
    for array, shape in [
        (w, (1314,)),
        (state, (n + 1, 41)),
        (scale, (6,)),
        (r, (n, 2)),
        (c, (n, 2)),
    ]:
        if array.shape != shape or array.dtype != np.float64 or not array.flags.c_contiguous:
            raise ValueError(f"Expected contiguous float64 data with shape {shape}")
    if not (0 <= left < right <= n and 0 <= delay <= 500 and state.flags.writeable):
        raise ValueError("Invalid rollout bounds or state buffer")
    code = _library().rollout(
        e.m._address,
        e.d._address,
        left,
        right,
        int(delay),
        int(train),
        w.ctypes.data,
        grad.ctypes.data,
        state.ctypes.data,
        scale.ctypes.data,
        r.ctypes.data,
        c.ctypes.data,
        ct.byref(loss),
    )
    if code or not np.isfinite(loss.value) or not np.isfinite(grad).all():
        raise RuntimeError(f"rollout error {code} at {delay} ms")
    return loss.value, grad / (right - left)


def episode(model, opt, delay, direction, *, eprop=False):
    r, c = path(direction, 1)
    s = start(len(r))
    scale = setting(model)
    total = 0
    for a in range(0, len(r), 500):
        b = min(a + 500, len(r))
        loss, grad = segment(weights(model), s, scale, r, c, delay, a, b, 2 if eprop else 1)
        opt.zero_grad(set_to_none=True)
        pos = 0
        for p in model.parameters():
            p.grad = torch.from_numpy(grad[pos : pos + p.numel()]).view_as(p)
            pos += p.numel()
        torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0, error_if_nonfinite=True)
        opt.step()
        total += loss * (b - a)
    return total / len(r)


def frozen(model, d, dirn="CW", val=False, cycles=5):
    r, c = path(dirn, cycles)
    s = start(len(r), val)
    segment(weights(model), s, setting(model), r, c, d, 0, len(r), False)
    return s[1:], c


def score(model, ds, details=None):
    scores = []
    for d in ds:
        vals = []
        contact = False
        for direction in ["CW", "CCW"]:
            s, c = frozen(model, d, direction, True, 1)
            vals.append(np.mean(((s[:, :2] * 3 - c) / model.angle_scale.numpy()) ** 2))
            contact = contact or np.any(s[:, 40])
        if details is not None:
            details.append(float(np.mean(vals)))
        scores.append(float(np.mean(vals) + 10 * contact))
    return float(np.mean(scores))


def train(out, seed, d, epochs=20, *, eprop=False, profile=False):
    dest = out / f"models/s{seed}/{d}"
    dest.mkdir(exist_ok=True, parents=True)

    model, _ = load_checkpoint(out / f"warm/s{seed}.pt", cfg)
    model.train()
    torch.manual_seed(seed)
    opt = torch.optim.Adam(model.parameters(), lr=0.001)
    rng = np.random.default_rng(1000 + seed)
    valset = [0, 75, 150] if d == "random" else [d]
    meta = {
        "seed": seed,
        "training_delay": d,
        "validation_delays_ms": valset,
        "feedback": "position and velocity",
        "epochs": epochs,
        "phase_step_deg": 4,
        "chunk_ms": 500,
        "warmup": "150 PD imitation updates at 0 ms",
        "learning_rate": 0.001,
        "directions": ["CW", "CCW"],
        "random_range_ms": [0, 150] if d == "random" else None,
        "algorithm": "BPTT, centered MuJoCo Jacobians",
        "phase_input": False,
        "hardware_validated": False,
    }
    if eprop:
        meta.update(
            algorithm="Rate-based symmetric E-prop",
            trace_ms=50,
            teaching_signal="current post-step joint error",
            inverse_gain=1 / 0.18,
        )
    logs = []
    best = float("inf")
    t0 = time.monotonic()
    for ep in range(1, epochs + 1):
        ds = rng.integers(0, 151, 2).tolist() if d == "random" else [d, d]
        tic = time.perf_counter()
        cpu = time.process_time()
        loss = [episode(model, opt, dt, dr, eprop=eprop) for dt, dr in zip(ds, ["CW", "CCW"])]
        elapsed_cpu = time.process_time() - cpu
        elapsed = time.perf_counter() - tic
        details = []
        val = score(model, valset, details)
        log = {"epoch": ep, "train_ms": ds, "loss": loss, "val": val}
        if profile or eprop:
            log.update(
                train_cpu_s=elapsed_cpu,
                train_wall_s=elapsed,
                validation_nrmse=float(np.sqrt(np.mean(details))),
            )
        logs.append(log)
        if val < best:
            best = val
            selected = ep
            saved = task_config(cfg)
            if d != "random":
                saved["delays"]["obs_delay_ms"] = d
            save_checkpoint(
                dest / "best.pt", model, saved, dict(meta, selected_epoch=ep, validation_score=val)
            )
        if ep in (1, 5, 10, 15, 20):
            print("epoch", seed, d, ep, round(val, 5), round(time.monotonic() - t0, 1), flush=True)
    (dest / "history.json").write_text(
        json.dumps(
            dict(
                **meta,
                epochs_completed=logs,
                selected_epoch=selected,
                best_score=best,
                sha256=hashlib.sha256((dest / "best.pt").read_bytes()).hexdigest(),
            ),
            indent=2,
        )
        + "\n"
    )
