"""PyTorch backward through native MuJoCo using centered transition Jacobians.

Forward steps the original plant, not a surrogate. Only deterministic two-hinge,
zero-activation models are supported by this initial implementation.
"""
import mujoco
import numpy as np
import torch
from robot_models.replica import build_model


class NativePlant:
    def __init__(self, config, epsilon=1e-6):
        if any(a['encoder_noise_std_motor_deg'] or a['encoder_step_motor_deg'] for a in config['axes']):
            raise ValueError('Initial BPTT trial requires zero encoder noise and quantization')
        self.m, _ = build_model(config)
        if self.m.nq != 2 or self.m.nv != 2 or self.m.nu != 2 or self.m.na:
            raise ValueError('BPTT bridge currently supports exactly two hinge DOFs and two torque controls')
        self.d = mujoco.MjData(self.m)
        self.epsilon = epsilon

    def advance(self, state, torque, derivatives=False):
        state, torque = np.asarray(state), np.asarray(torque)
        if state.shape != (4,) or torque.shape != (2,):
            raise ValueError('Expected a four-value state and two motor torques')
        mujoco.mj_resetData(self.m, self.d)
        self.d.qpos[:] = state[:2]
        self.d.qvel[:] = state[2:]
        self.d.ctrl[:] = torque
        mujoco.mj_forward(self.m, self.d)
        a = b = None
        if derivatives:
            a, b = np.empty((4, 4)), np.empty((4, 2))
            mujoco.mjd_transitionFD(self.m, self.d, self.epsilon, True, a, b, None, None)
        mujoco.mj_step(self.m, self.d)
        next_state = np.r_[self.d.qpos, self.d.qvel].copy()
        if not np.all(np.isfinite(next_state)) or np.max(np.abs(next_state[2:])) > 200:
            raise RuntimeError('Unstable training rollout')
        return next_state, a, b


class MuJoCoStep(torch.autograd.Function):
    @staticmethod
    def forward(ctx, state, torque, plant):
        if state.dtype != torch.float64 or torque.dtype != torch.float64:
            raise ValueError('Native MuJoCo bridge requires float64 tensors')
        if state.device.type != 'cpu' or torque.device.type != 'cpu':
            raise ValueError('Native MuJoCo bridge uses CPU tensors')
        derivatives = any(ctx.needs_input_grad[:2])
        result, a, b = plant.advance(state.detach().numpy(), torque.detach().numpy(), derivatives)
        if derivatives:
            ctx.save_for_backward(torch.as_tensor(a, dtype=state.dtype),
                                  torch.as_tensor(b, dtype=torque.dtype))
        return torch.as_tensor(result, dtype=state.dtype)

    @staticmethod
    def backward(ctx, grad_next):
        a, b = ctx.saved_tensors
        return a.T@grad_next, b.T@grad_next, None


def step(state, torque, plant):
    return MuJoCoStep.apply(state, torque, plant)
