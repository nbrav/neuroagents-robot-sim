"""Standalone tanh RNN producing bounded motor torques; no PD residual or phase input."""
import hashlib
import json
from pathlib import Path
import numpy as np
import torch
from torch import nn


def plant_signature(config):
    fields = ['physics_timestep_s', 'home_joint_deg', 'inactive_joint_mode', 'axes', 'servo']
    return hashlib.sha256(json.dumps({k: config[k] for k in fields}, sort_keys=True).encode()).hexdigest()


class MotorRNN(nn.Module):
    def __init__(self, angle_scale, speed_scale, torque_limit, hidden_size=32):
        super().__init__()
        self.hidden_size = hidden_size
        self.input_layer = nn.Linear(6, hidden_size, dtype=torch.float64)
        self.recurrent = nn.Linear(hidden_size, hidden_size, bias=False, dtype=torch.float64)
        self.readout = nn.Linear(hidden_size, 2, dtype=torch.float64)
        nn.init.orthogonal_(self.recurrent.weight, gain=.25)
        nn.init.normal_(self.readout.weight, std=.01)
        nn.init.zeros_(self.readout.bias)
        self.register_buffer('angle_scale', torch.as_tensor(angle_scale, dtype=torch.float64))
        self.register_buffer('speed_scale', torch.as_tensor(speed_scale, dtype=torch.float64))
        self.register_buffer('torque_limit', torch.as_tensor(torque_limit, dtype=torch.float64))

    @classmethod
    def from_config(cls, config, hidden_size=32):
        gears = np.array([a['gear_ratio'] for a in config['axes']])
        ranges = [config['trajectory'][k] for k in ['base_range_deg', 'arm_range_deg']]
        angle_scale = np.deg2rad(np.max(np.abs(ranges), axis=1))*gears
        return cls(angle_scale, np.deg2rad(config['servo']['speed_motor_deg_s']),
                   [a['motor_torque_limit_Nm'] for a in config['axes']], hidden_size)

    def normalize(self, reference, position, velocity):
        return torch.cat([reference/self.angle_scale, position/self.angle_scale,
                          velocity/self.speed_scale], dim=-1)

    def forward(self, observation, hidden):
        hidden = torch.tanh(self.input_layer(observation)+self.recurrent(hidden))
        torque = self.torque_limit*torch.tanh(self.readout(hidden))
        return torque, hidden

    def initial_hidden(self, batch=None):
        shape = (self.hidden_size,) if batch is None else (batch, self.hidden_size)
        return self.angle_scale.new_zeros(shape)


def save_checkpoint(path, model, config, training):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    from robot_models.replica import resolve_xml_path
    xml_path = resolve_xml_path(config)
    torch.save({'geometry_sha256': hashlib.sha256(xml_path.read_bytes()).hexdigest(),
                'format_version': 1, 'hidden_size': model.hidden_size,
                'state_dict': model.state_dict(), 'config': config,
                'plant_signature': plant_signature(config), 'training': training,
                'observation': ['profiled motor reference (2)', 'motor encoder angle (2)',
                                'motor encoder velocity (2)'],
                'action': 'two bounded motor-shaft torques, Nm'}, path)


def load_checkpoint(path, config=None):
    checkpoint = torch.load(path, map_location='cpu', weights_only=True)
    if checkpoint.get('format_version') != 1:
        raise ValueError('Unsupported RNN checkpoint format')
    from robot_models.replica import resolve_xml_path
    xml_path = resolve_xml_path(config if config is not None else checkpoint['config'])
    expected_geometry = checkpoint.get('geometry_sha256', checkpoint['config'].get('sources', {}).get('geometry', {}).get('sha256'))
    if expected_geometry is not None and hashlib.sha256(xml_path.read_bytes()).hexdigest() != expected_geometry:
        raise ValueError('Checkpoint geometry differs from the current robot XML')
    if config is not None and plant_signature(config) != checkpoint['plant_signature']:
        raise ValueError('Checkpoint robot/controller timing differs from this configuration')
    model = MotorRNN.from_config(checkpoint['config'], checkpoint['hidden_size'])
    model.load_state_dict(checkpoint['state_dict'])
    model.eval()
    return model, checkpoint


class RNNController:
    """No-gradient adapter used by the normal simulator and viewer."""
    def __init__(self, model, checkpoint_path=None, training_info=None):
        self.model = model
        self.checkpoint_path = checkpoint_path
        self.training_info = dict(training_info or {})
        self.reset()

    def reset(self):
        self.hidden = self.model.initial_hidden()

    def torque(self, reference, position, velocity):
        with torch.no_grad():
            args = [torch.as_tensor(x, dtype=torch.float64) for x in [reference, position, velocity]]
            observation = self.model.normalize(*args)
            torque, self.hidden = self.model(observation, self.hidden)
        return torque.numpy().copy()

    def metadata(self):
        info = {'type': 'standalone_tanh_rnn', 'hidden_units': self.model.hidden_size,
                'inputs': 'profiled motor reference, motor encoder angle and velocity',
                'phase_input': False, 'pd_residual': False}
        if self.training_info:
            info['training'] = self.training_info
        if self.checkpoint_path:
            info['checkpoint_sha256'] = hashlib.sha256(Path(self.checkpoint_path).read_bytes()).hexdigest()
        return info
