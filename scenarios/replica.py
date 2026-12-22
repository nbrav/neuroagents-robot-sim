"""Replay the supplied notebook targets in angular coordinates, not Cartesian space."""
import numpy as np


def relative_speed(trajectory):
    """Report phase rate relative to one figure-eight every 5.4 seconds."""
    return 5.4 * trajectory['phase_step_deg'] / (360 * trajectory['sample_period_s'])


class ReplicaTrajectory:
    def __init__(self, config):
        self.config = config
        self.kind = config.get('type', 'gerono_angular')
        if self.kind not in ('gerono_angular', 'lissajous_angular'):
            raise ValueError(f'Unsupported trajectory type: {self.kind}')
        self.direction = config['direction']
        if self.direction not in ('CW', 'CCW'):
            raise ValueError('Replica direction must be CW or CCW')
        step, cycles = config['phase_step_deg'], config['cycles']
        if not isinstance(step, int) or step <= 0 or step > 360:
            raise ValueError('phase_step_deg must be an integer from 1 to 360')
        if not isinstance(cycles, int) or cycles <= 0:
            raise ValueError('cycles must be a positive integer')
        self.period = float(config['sample_period_s'])
        if not np.isfinite(self.period) or self.period <= 0:
            raise ValueError('sample_period_s must be positive and finite')
        for key in ('base_range_deg', 'arm_range_deg'):
            bounds = np.asarray(config[key], dtype=float)
            if bounds.shape != (2,) or not np.all(np.isfinite(bounds)) or bounds[0] >= bounds[1]:
                raise ValueError(f'{key} must contain finite increasing bounds')
        start = config['start_phase_deg']
        if not isinstance(start, int):
            raise ValueError('start_phase_deg must be an integer')
        self.freq_x = int(config.get('freq_x', 1))
        self.freq_y = int(config.get('freq_y', 2))
        self.phase_offset = np.deg2rad(float(config.get('phase_offset_deg', 0.0)))
        end = start+360*cycles
        # Match Python range, including notebook behavior if step does not divide 360.
        self.phases = np.array(list(range(start, end+1, step) if self.direction == 'CW'
                                    else range(end, start-1, -step)), dtype=float)
        self.duration = len(self.phases)*self.period

    def sample(self, index):
        index = min(max(0, int(index)), len(self.phases)-1)
        phase = np.deg2rad(self.phases[index])
        b0, b1 = self.config['base_range_deg']
        a0, a1 = self.config['arm_range_deg']
        if self.kind == 'gerono_angular':
            horizontal = np.cos(phase)/(1+np.sin(phase)**2)
            vertical = np.sin(phase)*np.cos(phase)/(1+np.sin(phase)**2)
            convention = self.config.get('angle_convention', 'notebook_ranges')
            if convention == 'actual_amplitudes':
                vertical *= np.sqrt(2)
            elif convention != 'notebook_ranges':
                raise ValueError('Unknown angle convention')
            angles = np.array([b0+(horizontal+1)*.5*(b1-b0),
                               a0+(vertical+.5)*(a1-a0)])
        else:
            # True 1:2 Lissajous figure: peaks hit exact base_range_deg and arm_range_deg bounds.
            horizontal = np.cos(self.freq_x*phase+self.phase_offset)
            vertical = np.sin(self.freq_y*phase)
            angles = np.array([b0+(horizontal+1)*.5*(b1-b0),
                               a0+(vertical+1)*.5*(a1-a0)])
        return angles, phase
