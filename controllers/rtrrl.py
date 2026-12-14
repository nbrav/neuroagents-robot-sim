import hashlib
import math
from pathlib import Path
import numpy as np
import torch
from torch import nn
from controllers.rnn import plant_signature
from robot_models.replica import resolve_xml_path

class RTRRLModel(nn.Module):
    """biologically plausible local online recurrent controller (no BPTT, no plant Jacobians)."""
    def __init__(self, angle_scale, speed_scale, torque_limit, hidden_size=128, dt=0.001, tau_r=0.020, tau_e=0.060, rho=0.90, p_conn=0.20, seed=1):
        super().__init__()
        self.hidden_size = hidden_size
        self.dt = float(dt)
        self.tau_r = float(tau_r)
        self.tau_e = float(tau_e)
        self.alpha_r = min(1.0, self.dt / max(self.dt, self.tau_r))
        self.alpha_e = min(1.0, self.dt / max(self.dt, self.tau_e))
        self.register_buffer('angle_scale', torch.as_tensor(angle_scale, dtype=torch.float64))
        self.register_buffer('speed_scale', torch.as_tensor(speed_scale, dtype=torch.float64))
        self.register_buffer('torque_limit', torch.as_tensor(torque_limit, dtype=torch.float64))

        g = torch.Generator(device='cpu').manual_seed(seed)
        w_in = torch.randn(hidden_size, 6, generator=g, dtype=torch.float64) / math.sqrt(6.0)
        mask = (torch.rand(hidden_size, hidden_size, generator=g) < p_conn).to(torch.float64)
        w_rec = torch.randn(hidden_size, hidden_size, generator=g, dtype=torch.float64) * mask
        eigvals = torch.linalg.eigvals(w_rec).abs().max().item()
        if eigvals > 1e-8:
            w_rec = w_rec * (rho / eigvals)
        b_rec = 0.05 * torch.randn(hidden_size, generator=g, dtype=torch.float64)

        self.register_buffer('W_in', w_in)
        self.register_buffer('W_rec', w_rec)
        self.register_buffer('b_rec', b_rec)
        # fixed random feedback alignment matrix B
        B = torch.eye(2, dtype=torch.float64) + 0.1 * torch.randn(2, 2, generator=g, dtype=torch.float64)
        self.register_buffer('B', B)

        feat_dim = hidden_size + 6
        self.feat_dim = feat_dim
        self.register_buffer('W_out', torch.zeros(2, feat_dim, dtype=torch.float64))
        self.register_buffer('b_out', torch.zeros(2, dtype=torch.float64))

    @classmethod
    def from_config(cls, config, hidden_size=128, tau_r=0.020, tau_e=0.060, seed=1):
        gears = np.array([a['gear_ratio'] for a in config['axes']])
        ranges = [config['trajectory'][k] for k in ['base_range_deg', 'arm_range_deg']]
        angle_scale = np.deg2rad(np.max(np.abs(ranges), axis=1)) * gears
        return cls(
            angle_scale,
            np.deg2rad(config['servo']['speed_motor_deg_s']),
            [a['motor_torque_limit_Nm'] for a in config['axes']],
            hidden_size=hidden_size,
            dt=config['physics_timestep_s'],
            tau_r=tau_r,
            tau_e=tau_e,
            seed=seed,
        )

    def normalize(self, reference, position, velocity):
        return torch.cat([reference / self.angle_scale, position / self.angle_scale, velocity / self.speed_scale], dim=-1)

    def initial_hidden(self, batch=None):
        shape = (self.hidden_size,) if batch is None else (batch, self.hidden_size)
        return self.angle_scale.new_zeros(shape)

    def initial_elig(self, batch=None):
        shape = (self.feat_dim,) if batch is None else (batch, self.feat_dim)
        return self.angle_scale.new_zeros(shape)

    def step_features(self, observation, hidden):
        drive = observation @ self.W_in.t() + hidden @ self.W_rec.t() + self.b_rec
        h_new = (1.0 - self.alpha_r) * hidden + self.alpha_r * torch.tanh(drive)
        feat = torch.cat([h_new, observation], dim=-1)
        return h_new, feat

    def forward(self, observation, hidden):
        h_new, feat = self.step_features(observation, hidden)
        raw = feat @ self.W_out.t() + self.b_out
        torque = self.torque_limit * torch.tanh(raw)
        return torque, h_new, feat

def save_rtrrl_checkpoint(path, model, config, training):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    xml_path = resolve_xml_path(config)
    torch.save(
        {
            'geometry_sha256': hashlib.sha256(xml_path.read_bytes()).hexdigest(),
            'format_version': 1,
            'controller_type': 'rtrrl_rflo',
            'hidden_size': model.hidden_size,
            'tau_r': model.tau_r,
            'tau_e': model.tau_e,
            'state_dict': model.state_dict(),
            'config': config,
            'plant_signature': plant_signature(config),
            'training': training,
        },
        path,
    )


def load_rtrrl_checkpoint(path, config=None):
    checkpoint = torch.load(path, map_location='cpu', weights_only=True)
    if checkpoint.get('format_version') != 1 or checkpoint.get('controller_type') != 'rtrrl_rflo':
        raise ValueError('Unsupported RTRRL checkpoint format')
    xml_path = resolve_xml_path(config if config is not None else checkpoint['config'])
    expected_geometry = checkpoint.get('geometry_sha256')
    if expected_geometry is not None and hashlib.sha256(xml_path.read_bytes()).hexdigest() != expected_geometry:
        raise ValueError('Checkpoint geometry differs from the current robot XML')
    if config is not None and plant_signature(config) != checkpoint['plant_signature']:
        raise ValueError('Checkpoint robot/controller timing differs from this configuration')
    model = RTRRLModel.from_config(
        checkpoint['config'],
        hidden_size=checkpoint['hidden_size'],
        tau_r=checkpoint.get('tau_r', 0.020),
        tau_e=checkpoint.get('tau_e', 0.060),
    )
    model.load_state_dict(checkpoint['state_dict'])
    model.eval()
    return model, checkpoint

class RTRRLController:
    """evaluation (and optional online-learning) adapter for replicaexperiment."""

    def __init__(self, model, checkpoint_path=None, training_info=None, online=False, lr=0.05):
        self.model = model
        self.checkpoint_path = checkpoint_path
        self.training_info = dict(training_info or {})
        self.online = online
        self.lr = lr
        self.reset()

    def reset(self):
        self.hidden = self.model.initial_hidden()
        self.elig = self.model.initial_elig()

    def torque(self, reference, position, velocity):
        with torch.no_grad():
            ref_t = torch.as_tensor(reference, dtype=torch.float64)
            pos_t = torch.as_tensor(position, dtype=torch.float64)
            vel_t = torch.as_tensor(velocity, dtype=torch.float64)
            obs = self.model.normalize(ref_t, pos_t, vel_t)
            torque, self.hidden, feat = self.model(obs, self.hidden)
            if self.online:
                self.elig = (1.0 - self.model.alpha_e) * self.elig + self.model.alpha_e * feat
                err = (ref_t - pos_t) / self.model.angle_scale - 0.15 * (vel_t / self.model.speed_scale)
                credit = err @ self.model.B.t()
                self.model.W_out.add_(self.lr * (torch.outer(credit, self.elig) - 1e-3 * self.model.W_out))
                self.model.W_out.clamp_(-5.0, 5.0)
                self.model.b_out.add_(self.lr * (credit - 1e-3 * self.model.b_out))
                self.model.b_out.clamp_(-5.0, 5.0)
        return torque.numpy().copy()

    def metadata(self):
        info = {
            'type': 'rtrrl_rflo',
            'hidden_units': self.model.hidden_size,
            'tau_e_s': self.model.tau_e,
            'online_adaptation': self.online,
            'inputs': 'profiled motor reference, delayed motor encoder angle and velocity',
            'phase_input': False,
            'pd_residual': False,
        }
        if self.training_info:
            info['training'] = self.training_info
        if self.checkpoint_path:
            info['checkpoint_sha256'] = hashlib.sha256(Path(self.checkpoint_path).read_bytes()).hexdigest()
        return info