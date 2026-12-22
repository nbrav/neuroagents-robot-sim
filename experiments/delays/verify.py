"""Check delayed native gradients across window boundaries against PyTorch."""

import numpy as np
import torch

from controllers.rnn import RNNController, load_checkpoint
from simulation.replica import ReplicaExperiment
from training.bptt import FeedbackBuffer
from training.dynamics import NativePlant, step
from training.task import feedback, task_config

from .engine import cfg, frozen, path, segment, setting, start, weights


def verify(out):
    model, _ = load_checkpoint(out / "warm/s7.pt", cfg)
    r, c = path("CW", 1)
    for delay in [0, 75, 200]:
        test = task_config(cfg)
        test["delays"]["obs_delay_ms"] = delay
        sim = ReplicaExperiment(test, controller=RNNController(model))
        buf = FeedbackBuffer(sim)
        plant = NativePlant(test)
        scale = setting(model)
        s = start(len(r))
        h = model.initial_hidden()
        x = torch.zeros(4, dtype=torch.float64)
        prev = x[:2]
        for a, b in [(0, 500), (500, 800)]:
            L, g = segment(weights(model), s, scale, r, c, delay, a, b, True)
            losses = []
            buf.detach()
            x = x.detach()
            h = h.detach()
            prev = prev.detach()
            for k in range(a, b):
                q, v = buf.observe(x)
                u, h = model(model.normalize(torch.as_tensor(r[k]), q, v), h)
                x = step(x, u, plant)
                losses.append(
                    ((feedback(x, sim)[0] - torch.as_tensor(c[k])) / model.angle_scale)
                    .square()
                    .mean()
                    + 1e-4
                    * (
                        (u / model.torque_limit).square().mean()
                        + ((u - prev) / model.torque_limit).square().mean()
                    )
                )
                prev = u
            loss = torch.stack(losses).mean()
            model.zero_grad()
            loss.backward()
            gg = np.concatenate([p.grad.numpy().ravel() for p in model.parameters()])
            print(
                "Delay (ms), window start, loss difference, relative gradient error",
                delay,
                a,
                abs(L - loss.item()),
                np.linalg.norm(gg - g) / np.linalg.norm(gg),
                flush=True,
            )
            np.testing.assert_allclose(L, loss.item(), rtol=1e-9, atol=1e-12)
            assert np.linalg.norm(gg - g) / np.linalg.norm(gg) < 1e-5
        y, _ = frozen(model, delay, cycles=1)
        for k in range(800):
            sim.step()
        np.testing.assert_allclose(y[799, :4], np.r_[sim.d.qpos, sim.d.qvel], atol=1e-9)
        np.testing.assert_allclose(y[799, 38:40], sim.d.site("tool_tip").xpos[1:], atol=1e-10)
    print("Verified rollout, delayed gradient, window boundaries and tool position")
