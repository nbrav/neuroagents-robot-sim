"""Replay one delayed trajectory with the original adapter and validate timing metrics."""

import sys
from pathlib import Path

import numpy as np

from controllers.rnn import load_checkpoint
from experiments.delays.engine import cfg, path
from experiments.delays.evaluate import native

from .test import extra, torch_replay


def check_replay(root):
    model, _ = load_checkpoint(root / "bptt/models/s7/0/best.pt", cfg)
    actual = torch_replay(model, 200)
    reference, _ = native(model, 200)
    np.testing.assert_allclose(actual, reference, atol=1e-11, rtol=1e-11)
    r, c = path("CW", 5)
    example = np.zeros_like(actual)
    example[:27000, :2] = np.roll(c[:27000] / 3, 75, axis=0)
    x, _ = extra(example)
    for joint, i in [("base", 1), ("arm", 2)]:
        assert x[joint + "_lag_ms"] == 75
        np.testing.assert_allclose(x[joint + "_phase_deg"], 75 * 360 * i / 5400, atol=1e-8)
    print("Contact replay, lag and phase sign passed.")


if __name__ == "__main__":
    check_replay(Path(sys.argv[1]))
