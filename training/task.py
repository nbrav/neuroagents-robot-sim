"""Shared references, observations and native-simulator evaluation for PD and RNN."""
from copy import deepcopy
import numpy as np
import mujoco
import torch
from controllers.replica_pd import advance_profile, pd_torque
from controllers.rnn import RNNController
from simulation.replica import ReplicaExperiment


def task_config(config, phase_step=None, direction='CW', cycles=1):
    result = deepcopy(config)
    result['trajectory'].update(direction=direction, cycles=cycles)
    if phase_step is not None:
        result['trajectory']['phase_step_deg'] = phase_step
    return result


def references(experiment):
    e = experiment
    reference, velocity = np.zeros(2), np.zeros(2)
    refs, commands = [], []
    for i in range(e.total_steps):
        desired, _ = e.trajectory.sample(i//e.command_steps)
        target = np.deg2rad(desired)*e.gears
        reference, velocity = advance_profile(reference, velocity, target, e.max_speed, e.max_acc,
                                               e.m.opt.timestep)
        refs.append(reference.copy()); commands.append(target)
    return torch.as_tensor(np.array(refs)), torch.as_tensor(np.array(commands))


def feedback(state, experiment):
    e = experiment
    gear = state.new_tensor(e.signed_gears)
    home = state.new_tensor(e.home)
    qadr, vadr = e.qadr.tolist(), e.vadr.tolist()
    return gear*(state[:2][qadr]-home), gear*state[2:][vadr]


class RecorderPD:
    def __init__(self, experiment):
        self.kp, self.kd = experiment.kp, experiment.kd
        self.inputs, self.actions = [], []

    def reset(self):
        self.inputs, self.actions = [], []

    def metadata(self):
        return {'type': 'pd_teacher'}

    def torque(self, reference, position, velocity):
        request = pd_torque(reference, position, velocity, self.kp, self.kd)
        self.inputs.append(np.r_[reference, position, velocity])
        self.actions.append(request.copy())
        return request


def teacher_data(config):
    observations, torques = [], []
    for direction in ['CW', 'CCW']:
        cfg = task_config(config, direction=direction)
        e = ReplicaExperiment(cfg)
        recorder = RecorderPD(e)
        e.controller = recorder
        for _ in range(e.total_steps):
            e.step()
        observations.append(np.asarray(recorder.inputs))
        torques.append(np.clip(recorder.actions, -e.limit, e.limit))
    return observations, torques


def evaluate(config, model=None, initial_offset_deg=(0., 0.), csv_path=None, plot_path=None):
    controller = RNNController(model) if model is not None else None
    e = ReplicaExperiment(config, controller=controller)
    e.d.qpos[e.qadr] += np.deg2rad(initial_offset_deg)
    mujoco.mj_forward(e.m, e.d)
    effort, change, squared = np.zeros(2), np.zeros(2), np.zeros(2)
    scale = np.deg2rad([max(abs(x) for x in config['trajectory'][k])
                       for k in ['base_range_deg', 'arm_range_deg']])
    previous = np.zeros(2)
    peak_speed = np.zeros(2)
    for _ in range(e.total_steps):
        e.step()
        # Scoring uses true angles, not phase-shifted shape matching.
        actual = e.signed_gears*(e.d.qpos[e.qadr]-e.home)/e.gears
        error = actual-np.deg2rad(e.command_deg)
        squared += error*error
        peak_speed = np.maximum(peak_speed, np.abs(e.d.qvel[e.vadr]))
        effort += (e.d.ctrl/e.limit)**2
        change += ((e.d.ctrl-previous)/e.limit)**2
        previous = e.d.ctrl.copy()
    rms = np.rad2deg(np.sqrt(squared/e.total_steps))
    rows = np.asarray(e.records)
    max_error = np.max(np.abs(rows[:, :2]-rows[:, 2:4]), axis=0)
    result = {'rms_error_deg': rms.tolist(), 'max_command_sample_error_deg': max_error.tolist(),
              'normalized_mse': float(np.mean((np.deg2rad(rms)/scale)**2)),
              'mean_normalized_effort': float(np.mean(effort/e.total_steps)),
              'mean_normalized_torque_change': float(np.mean(change/e.total_steps)),
              'contact_steps': e.contact_steps, 'physics_steps': e.total_steps,
              'limited_steps': e.saturated_steps, 'direction': config['trajectory']['direction'],
              'feedback_delay_ms': e.obs_delay_steps * (1000 * e.m.opt.timestep),
              'velocity_delay_ms': e.velocity_delay_steps * (1000 * e.m.opt.timestep),
              'peak_joint_speed_deg_s': np.rad2deg(peak_speed).tolist(),
              'phase_step_deg': config['trajectory']['phase_step_deg'],
              'initial_offset_deg': list(initial_offset_deg)}
    if plot_path:
        e.save_plot(plot_path)
    if csv_path:
        import csv
        from simulation.replica import FIELDS
        with open(csv_path, 'w', newline='') as stream:
            writer = csv.writer(stream); writer.writerow(FIELDS); writer.writerows(e.records)
    return result
