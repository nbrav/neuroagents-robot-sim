"""Verify archived results, checkpoint compatibility and delayed feedback without training."""

import csv
import tempfile
from pathlib import Path

import numpy as np
import torch

from controllers.rnn import load_checkpoint
from experiments.delays import DELAYS, PD_DELAYS, REFERENCE
from experiments.delays.report import restore, results_table, summarize
from simulation.replica import ReplicaExperiment, load_config
from training.bptt import FeedbackBuffer
from training.task import feedback


def check_buffer():
    cfg = load_config()
    cfg["delays"] = {"obs_delay_ms": 60, "local_velocity": False}
    sim = ReplicaExperiment(cfg)
    buffer = FeedbackBuffer(sim)
    x = torch.tensor([0.01, -0.02, 0.03, -0.04], dtype=torch.float64, requires_grad=True)
    for i in range(60):
        q, v = buffer.observe(x if i == 0 else x * 2)
        assert not q.any() and not v.any()
    q, v = buffer.observe(x * 3)
    expected = feedback(x, sim)
    torch.testing.assert_close(q, expected[0])
    torch.testing.assert_close(v, expected[1])
    (q.sum() + v.sum()).backward()
    np.testing.assert_allclose(x.grad.numpy(), np.tile(sim.signed_gears, 2))
    buffer.detach()
    q, v = buffer.observe(x)
    assert not q.requires_grad and not v.requires_grad
    torch.testing.assert_close(q, expected[0] * 2)
    torch.testing.assert_close(v, expected[1] * 2)


def check_results(out):
    restore(out)
    summarize(out)
    results_table(out)
    for filename in ["by_seed.csv", "summary.csv", "checkpoints.csv", "results.md"]:
        assert (out / filename).read_text(encoding="utf-8") == (REFERENCE / filename).read_text(
            encoding="utf-8"
        ), filename
    cfg = load_config()
    for ck in (out / "models").glob("*/*/best.pt"):
        _, meta = load_checkpoint(ck, cfg)
        assert str(meta["training"]["training_delay"]) == ck.parent.name
        assert f"s{meta['training']['seed']}" == ck.parent.parent.name
    with (REFERENCE / "pd_sweep.csv").open() as f:
        sweep = {int(r["delay_ms"]): r for r in csv.DictReader(f)}
    assert list(sweep) == PD_DELAYS
    with (out / "by_seed.csv").open() as f:
        pd = {int(r["delay_ms"]): r for r in csv.DictReader(f) if r["controller"] == "PD"}
    assert list(pd) == DELAYS
    for delay in set(pd) & set(sweep):
        for k, v in sweep[delay].items():
            np.testing.assert_allclose(float(pd[delay][k]), float(v), rtol=1e-10, atol=1e-9)


if __name__ == "__main__":
    torch.set_num_threads(1)
    check_buffer()
    with tempfile.TemporaryDirectory() as d:
        check_results(Path(d))
    print(
        "PASS: feedback history and gradients, all saved models, aggregate reports and PD overlap"
    )
