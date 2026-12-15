"""Configure tracking presets and interpret speed limits."""
from copy import deepcopy
import numpy as np


def apply_preset(config, preset_id=None, sample_period_ms=None, speed_basis=None):
    result = deepcopy(config)
    protocol = result['protocol']
    if speed_basis is not None:
        if speed_basis not in ('motor', 'joint'):
            raise ValueError('Speed basis must be motor or joint')
        protocol['speed_basis'] = speed_basis
    if preset_id is not None:
        matches = [p for p in protocol['presets'] if p['id'] == preset_id]
        if len(matches) != 1:
            raise ValueError(f'Unknown tracking preset: {preset_id}')
        p = matches[0]
        result['trajectory'].update(base_range_deg=[-p['x_deg'], p['x_deg']],
                                    arm_range_deg=[-p['y_deg'], p['y_deg']],
                                    phase_step_deg=p['phase_step_deg'])
        protocol['selected_preset'] = preset_id
        speeds = np.asarray(p['speed_deg_s'], dtype=float)
        if protocol['speed_basis'] == 'joint':
            speeds *= [a['gear_ratio'] for a in result['axes']]
        result['servo']['speed_motor_deg_s'] = speeds.tolist()
    elif speed_basis is not None:
        return apply_preset(result, protocol['selected_preset'], sample_period_ms)
    if sample_period_ms is not None:
        if not np.isfinite(sample_period_ms) or sample_period_ms <= 0:
            raise ValueError('Command/logging interval must be positive and finite')
        result['trajectory']['sample_period_s'] = float(sample_period_ms)/1000
    return result
