"""Replay the supplied notebook targets in angular coordinates, not Cartesian space."""
import numpy as np


class ReplicaTrajectory:
    def __init__(self, config):
        self.config = config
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
        end = start+360*cycles
        # Match Python range, including notebook behavior if step does not divide 360.
        self.phases = np.array(list(range(start, end+1, step) if self.direction == 'CW'
                                    else range(end, start-1, -step)), dtype=float)
        self.duration = len(self.phases)*self.period

    def sample(self, index):
        index = min(max(0, int(index)), len(self.phases)-1)
        phase = np.deg2rad(self.phases[index])
        horizontal = np.cos(phase)/(1+np.sin(phase)**2)
        vertical = np.sin(phase)*np.cos(phase)/(1+np.sin(phase)**2)
        b0, b1 = self.config['base_range_deg']
        a0, a1 = self.config['arm_range_deg']
        angles = np.array([b0+(horizontal+1)*.5*(b1-b0),
                           a0+(vertical+.5)*(a1-a0)])
        return angles, phase
