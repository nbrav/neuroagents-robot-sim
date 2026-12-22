"""Read-only viewer information for PD and recurrent-controller runs."""
from pathlib import Path
import mujoco
import numpy as np
from scenarios.replica import relative_speed


def _clean(text, length=48):
    return str(text).replace('\n', ' ').replace('\r', ' ').encode('ascii', 'replace').decode()[:length]


def _pair(values, precision=2):
    return ' / '.join(f'{float(x):.{precision}f}' for x in values)


class RunHUD:
    def __init__(self, experiment):
        self.e = experiment
        self.samples_seen = 0
        self.squared_error = np.zeros(2)
        controller = experiment.controller
        self.is_rnn = controller is not None and hasattr(controller, 'model')
        if self.is_rnn:
            self.controller_name = f'RNN ({controller.model.hidden_size} tanh units)'
            self.run_type = 'Frozen inference (no learning)'
            self.training = getattr(controller, 'training_info', {}) or {}
            checkpoint = getattr(controller, 'checkpoint_path', None)
            self.checkpoint = (Path(checkpoint).parent.name+'/'+Path(checkpoint).name
                               if checkpoint else 'In-memory weights')
        elif controller is None:
            self.controller_name = 'Plain PD'
            self.run_type = 'Closed-loop baseline'
            self.training = {}
        else:
            self.controller_name = type(controller).__name__
            self.run_type = 'Custom controller evaluation'
            self.training = {}

    def texts(self):
        e = self.e
        cfg = e.config['trajectory']
        # Metrics use only newly recorded command samples; no sensor reads/RNG.
        if len(e.records) < self.samples_seen:
            self.samples_seen = 0
            self.squared_error[:] = 0
        for row in e.records[self.samples_seen:]:
            error = np.array(row[:2])-np.array(row[2:4])
            self.squared_error += error*error
        self.samples_seen = len(e.records)
        rms = _pair(np.sqrt(self.squared_error/self.samples_seen)) if self.samples_seen else '-- / --'
        actual = np.rad2deg((e.d.qpos[e.qadr]-e.home)*e.signed_gears/e.gears)
        error = e.command_deg-actual
        duration = e.total_steps*e.m.opt.timestep
        elapsed = min(e.count, e.total_steps)*e.m.opt.timestep
        progress = min(1., e.count/max(1, e.total_steps))
        cycle = min(cfg['cycles'], 1+int(e.command_index*cfg['phase_step_deg']//360))
        speed = relative_speed(cfg)
        period = 360/cfg['phase_step_deg']*cfg['sample_period_s']
        status = 'COMPLETE' if e.count >= e.total_steps else ('READY' if e.count == 0 else 'RUNNING')
        heading = ['ROBOT REPLICA', 'RNN EVALUATION' if self.is_rnn else 'PD BASELINE']
        if e.controller is not None and not self.is_rnn:
            heading[1] = 'CONTROLLER EVALUATION'
        heading.append(status)
        label = getattr(e, 'run_label', None)
        run_labels = ['Controller', 'Run', 'Traversal', 'Target speed', 'Loop period', 'Cycle', 'Sim time', 'Progress', 'Run seed']
        run_values = [self.controller_name, self.run_type, cfg['direction']+' (notebook order)',
                      f'{speed:.2f}x (step {cfg["phase_step_deg"]} deg)',
                      f'~{period:.2f} s', f'{cycle} / {cfg["cycles"]}',
                      f'{elapsed:.2f} / {duration:.2f} s',
                      '['+'='*int(20*progress)+'.'*(20-int(20*progress))+f'] {progress:.0%}', str(e.seed)]
        dt_ms = e.m.opt.timestep * 1000
        run_labels += ['Command interval', 'Position delay', 'Velocity delay']
        run_values += [f'{e.trajectory.period*1000:g} ms', f'{e.obs_delay_steps*dt_ms:g} ms',
                       f'{e.velocity_delay_steps*dt_ms:g} ms']
        if self.is_rnn:
            run_labels.append('Checkpoint');run_values.append(_clean(self.checkpoint, 40))
            if 'selected_epoch' in self.training:
                run_labels.append('Selected epoch');run_values.append(str(self.training['selected_epoch']))
        else:
            run_labels += ['Kp (motor)', 'Kd (motor)']
            run_values += [_pair(e.kp), _pair(e.kd, 3)]
        if label:
            run_labels.append('Run label');run_values.append(_clean(label, 28))
        metric_labels = ['ANGULAR TRACKING', 'True error (deg)', 'Logged RMS (deg)',
                         'Motor torque (Nm)', 'Torque use', 'Contacts']
        metric_values = ['base / arm', _pair(error), rms, _pair(e.d.ctrl, 3),
                         _pair(100*np.abs(e.d.ctrl)/e.limit, 0)+' %',
                         f'{e.d.ncon} now / {e.contact_steps} steps']
        legend = ['TARGET / ACTUAL', 'Orange  - commanded tool path',
                  'Yellow  - current target', 'Blue    - actual tool trace',
                  'Angular task | 2 active joints', 'Simulation - hardware match pending']
        # mjr_overlay font identifiers are mjtFont, not font scaling percentages.
        return [(mujoco.mjtFont.mjFONT_BIG, mujoco.mjtGridPos.mjGRID_TOPLEFT,
                 '\n'.join(heading), ''),
                (mujoco.mjtFont.mjFONT_NORMAL, mujoco.mjtGridPos.mjGRID_TOPRIGHT,
                 '\n'.join(run_labels), '\n'.join(run_values)),
                (mujoco.mjtFont.mjFONT_NORMAL, mujoco.mjtGridPos.mjGRID_BOTTOMLEFT,
                 '\n'.join(legend), ''),
                (mujoco.mjtFont.mjFONT_NORMAL, mujoco.mjtGridPos.mjGRID_BOTTOMRIGHT,
                 '\n'.join(metric_labels), '\n'.join(metric_values))]
