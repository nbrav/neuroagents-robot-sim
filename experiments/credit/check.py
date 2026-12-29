"""Cross-check native symmetric eligibility propagation with array operations."""

import numpy as np

from controllers.rnn import load_checkpoint
from experiments.delays.engine import (
    cfg,
    frozen,
    path,
    segment,
    setting,
    start,
    weights,
)
from experiments.delays.verify import verify


def reference(model, r, c, s, delay, left, right):
    scale = setting(model)
    diag = np.diag(model.recurrent.weight.detach().numpy())
    readout = model.readout.weight.detach().numpy()
    local = np.zeros((32, 39))
    filtered = np.zeros((2, 1314))
    previous = np.zeros_like(filtered)
    total = np.zeros(1314)
    beta = np.exp(-1 / 50)
    for k in range(left, right):
        obs = s[k - delay, :4] * 3 / scale[:4] if k >= delay else np.zeros(4)
        pre = np.r_[r[k] / scale[:2], obs, 1.0, s[k, 4:36]]
        h = s[k + 1, 4:36]
        local = (1 - h[:, None] ** 2) * (pre + diag[:, None] * local)
        actions = s[k + 1, 36:38] / scale[4:]
        eligibility = np.empty_like(filtered)
        for j in range(2):
            proj = local * readout[j, :, None]
            eligibility[j] = (1 - actions[j] ** 2) * np.r_[
                proj[:, :6].ravel(),
                proj[:, 6],
                proj[:, 7:].ravel(),
                np.outer(np.eye(2)[j], h).ravel(),
                np.eye(2)[j],
            ]
        filtered = beta * filtered + (1 - beta) * eligibility
        error = (3 * s[k + 1, :2] - c[k]) / scale[:2]
        du = actions - s[k, 36:38] / scale[4:]
        total += (error * scale[4:] / (0.18 * scale[:2])) @ filtered + 1e-4 * (
            actions @ eligibility + du @ (eligibility - previous)
        )
        previous = eligibility.copy()
    return total / (right - left)


def check(out):
    verify(out)
    model, _ = load_checkpoint(out / "warm/s7.pt", cfg)
    r, c = path("CW", 1)
    for delay in [0, 75, 200]:
        s = start(len(r))
        for a, b in [(0, 500), (500, 800)]:
            loss, g = segment(weights(model), s, setting(model), r, c, delay, a, b, 2)
            ref = reference(model, r, c, s, delay, a, b)
            np.testing.assert_allclose(g, ref, rtol=1e-9, atol=1e-12)
        forward, _ = frozen(model, delay, cycles=1)
        np.testing.assert_allclose(s[1:801, :38], forward[:800, :38], atol=1e-10, rtol=1e-10)
    print(
        "Passed: all 1314 E-prop parameter updates and forward states at 0, 75, 200 ms across a boundary.",
        flush=True,
    )
