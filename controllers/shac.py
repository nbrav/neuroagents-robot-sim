import hashlib
import json
from pathlib import Path
import numpy as np
import torch
from torch import nn
from controllers.rnn import plant_signature
from robot_models.replica import resolve_xml_path

class SHACActor(nn.Module):
    """GRU actor emitting bounded motor-shaft torques from delayed motor references and feedback."""

    def __init__(self, angle_scale, speed_scale, torque_limit, hidden_size=32):
        super().__init__()
        self.hidden_size = hidden_size
        self.gru = nn.GRUCell(6, hidden_size, dtype=torch.float64)
        self.readout = nn.Linear(hidden_size, 2, dtype=torch.float64)
        nn.init.xavier_uniform_(self.gru.weight_ih)
        nn.init.orthogonal_(self.gru.weight_hh)
        nn.init.zeros_(self.gru.bias_ih)
        nn.init.zeros_(self.gru.bias_hh)
        nn.init.normal_(self.readout.weight, std=0.01)
        nn.init.zeros_(self.readout.bias)
        self.register_buffer('angle_scale', torch.as_tensor(angle_scale, dtype=torch.float64))
        self.register_buffer('speed_scale', torch.as_tensor(speed_scale, dtype=torch.float64))
        self.register_buffer('torque_limit', torch.as_tensor(torque_limit, dtype=torch.float64))

    @classmethod
    def from_config(cls, config, hidden_size=32):
        gears = np.array([a['gear_ratio'] for a in config['axes']])
        ranges = [config['trajectory'][k] for k in ['base_range_deg', 'arm_range_deg']]
        angle_scale = np.deg2rad(np.max(np.abs(ranges), axis=1)) * gears
        return cls(
            angle_scale,
            np.deg2rad(config['servo']['speed_motor_deg_s']),
            [a['motor_torque_limit_Nm'] for a in config['axes']],
            hidden_size,
        )

    def normalize(self, reference, position, velocity):
        return torch.cat(
            [reference / self.angle_scale, position / self.angle_scale, velocity / self.speed_scale],
            dim=-1,
        )

    def forward(self, observation, hidden):
        hidden = self.gru(observation, hidden)
        torque = self.torque_limit * torch.tanh(self.readout(hidden))
        return torque, hidden

    def initial_hidden(self, batch=None):
        shape = (self.hidden_size,) if batch is None else (batch, self.hidden_size)
        return self.angle_scale.new_zeros(shape)

class SHACCritic(nn.Module):
    """asymmetric value critic predicting non-negative discounted future tracking cost."""

    def __init__(self, input_dim=10, hidden_dim=64):
        super().__init__()
        self.net = nn.Sequential(
            nn.Linear(input_dim, hidden_dim, dtype=torch.float64),
            nn.ELU(),
            nn.Linear(hidden_dim, hidden_dim, dtype=torch.float64),
            nn.ELU(),
            nn.Linear(hidden_dim, 1, dtype=torch.float64),
        )
        nn.init.zeros_(self.net[-1].bias)

    def forward(self, x):
        return torch.nn.functional.softplus(self.net(x).squeeze(-1))

def save_shac_checkpoint(path, actor, config, training, critic=None):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    xml_path = resolve_xml_path(config)
    payload = {
        'geometry_sha256': hashlib.sha256(xml_path.read_bytes()).hexdigest(),
        'format_version': 1,
        'controller_type': 'shac_gru',
        'hidden_size': actor.hidden_size,
        'state_dict': actor.state_dict(),
        'config': config,
        'plant_signature': plant_signature(config),
        'training': training,
        'observation': ['profiled motor reference (2)', 'motor encoder angle (2)', 'motor encoder velocity (2)'],
        'action': 'two bounded motor-shaft torques, Nm',
    }
    if critic is not None:
        payload['critic_state_dict'] = critic.state_dict()
    torch.save(payload, path)

def load_shac_checkpoint(path, config=None):
    checkpoint = torch.load(path, map_location='cpu', weights_only=True)
    if checkpoint.get('format_version') != 1 or checkpoint.get('controller_type') != 'shac_gru':
        raise ValueError('Unsupported SHAC checkpoint format')
    xml_path = resolve_xml_path(config if config is not None else checkpoint['config'])
    expected_geometry = checkpoint.get('geometry_sha256')
    if expected_geometry is not None and hashlib.sha256(xml_path.read_bytes()).hexdigest() != expected_geometry:
        raise ValueError('Checkpoint geometry differs from the current robot XML')
    if config is not None and plant_signature(config) != checkpoint['plant_signature']:
        raise ValueError('Checkpoint robot/controller timing differs from this configuration')
    actor = SHACActor.from_config(checkpoint['config'], checkpoint['hidden_size'])
    actor.load_state_dict(checkpoint['state_dict'])
    actor.eval()
    return actor, checkpoint

class SHACController:
    """no-gradient evaluation adapter matching ReplicaExperiment controller interface."""

    def __init__(self, actor, checkpoint_path=None, training_info=None):
        self.model = actor
        self.checkpoint_path = checkpoint_path
        self.training_info = dict(training_info or {})
        self.reset()

    def reset(self):
        self.hidden = self.model.initial_hidden()

    def torque(self, reference, position, velocity):
        with torch.no_grad():
            args = [torch.as_tensor(x, dtype=torch.float64) for x in (reference, position, velocity)]
            obs = self.model.normalize(*args)
            torque, self.hidden = self.model(obs, self.hidden)
        return torque.numpy().copy()

    def metadata(self):
        info = {
            'type': 'shac_gru',
            'hidden_units': self.model.hidden_size,
            'inputs': 'profiled motor reference, delayed motor encoder angle and velocity',
            'phase_input': False,
            'pd_residual': False,
        }
        if self.training_info:
            info['training'] = self.training_info
        if self.checkpoint_path:
            info['checkpoint_sha256'] = hashlib.sha256(Path(self.checkpoint_path).read_bytes()).hexdigest()
        return info