"""Source-matched notebook protocol plus an explicitly provisional physical plant."""
from collections import deque
from copy import deepcopy
from pathlib import Path
import hashlib
import json
import mujoco
import numpy as np
from controllers.replica_pd import pd_torque, advance_profile
from robot_models.replica import build_model, resolve_xml_path
from scenarios.replica import ReplicaTrajectory

DEFAULT_CONFIG = Path(__file__).resolve().parents[1]/'configs/replica_candidate.json'
FIELDS = ['ideal_x', 'ideal_y', 'real_x', 'real_y', 'gyro_angle_x', 'gyro_angle_y',
          'gyro_speed_x', 'gyro_speed_y', 'time_s', 'phase_deg',
          'reference_motor_x_deg', 'reference_motor_y_deg',
          'encoder_motor_x_deg', 'encoder_motor_y_deg',
          'true_joint_x_deg', 'true_joint_y_deg',
          'applied_motor_torque_x_Nm', 'applied_motor_torque_y_Nm',
          'requested_motor_torque_x_Nm', 'requested_motor_torque_y_Nm',
          'sim_gyro_rate_x_deg_s', 'sim_gyro_rate_y_deg_s',
          'tool_x_m', 'tool_y_m', 'tool_z_m', 'contacts']


def load_config(path=DEFAULT_CONFIG):
    config = json.loads(Path(path).read_text())
    validate_config(config)
    return config


def validate_config(config):
    if config['schema_version'] != 1:
        raise ValueError('Unsupported replica config version')
    dt = config['physics_timestep_s']
    if not np.isfinite(dt) or dt <= 0:
        raise ValueError('Physics timestep must be positive and finite')
    path = ReplicaTrajectory(config['trajectory'])
    if not np.isclose(path.period/dt, round(path.period/dt), atol=1e-10, rtol=0):
        raise ValueError('Notebook sample period must be an integer multiple of physics timestep')
    if len(config['axes']) != 2:
        raise ValueError('Two motor axes are required')
    for axis in config['axes']:
        positive = ['gear_ratio', 'kp_motor_Nm_per_rad', 'motor_torque_limit_Nm']
        nonnegative = ['kd_motor_Nm_s_per_rad', 'rotor_inertia_kg_m2', 'encoder_step_motor_deg',
                       'encoder_noise_std_motor_deg', 'gyro_noise_std_deg_s']
        for key in positive+nonnegative+['gyro_bias_deg_s']:
            value = axis[key]
            if not np.isfinite(value) or (key in positive and value <= 0) or (key in nonnegative and value < 0):
                raise ValueError(f'Invalid axis parameter: {key}')
        if axis['motor_sign'] not in (-1, 1):
            raise ValueError('Motor sign must be -1 or 1')
        direction = np.asarray(axis['gyro_axis_local'], dtype=float)
        if direction.shape != (3,) or not np.all(np.isfinite(direction)) or not np.isclose(np.linalg.norm(direction), 1):
            raise ValueError('Gyro axis must be a unit 3-vector')
    for key in ['speed_motor_deg_s', 'acceleration_motor_deg_s2']:
        values = np.asarray(config['servo'][key], dtype=float)
        if values.shape != (2,) or not np.all(np.isfinite(values)) or np.any(values <= 0):
            raise ValueError(f'{key} must contain two finite positive values')
    delays = config.get('delays', {})
    if not isinstance(delays.get('local_velocity', False), bool):
        raise ValueError('local_velocity must be a boolean')
    for key in ('obs_delay_ms', 'act_delay_ms'):
        val = float(delays.get(key, 0.0))
        if not np.isfinite(val) or val < 0:
            raise ValueError(f'Invalid delay parameter: {key}')
        steps = val / (1000.0 * dt)
        if not np.isclose(steps, round(steps), atol=1e-9, rtol=0):
            raise ValueError(f'{key} must be an integer multiple of physics timestep')


class ReplicaExperiment:
    """Two controlled motor axes on the configured two-axis arm, without compensation.

    Hidden joint state is for physics/evaluation; PD uses motor encoder readings.
    Gyros integrate body angular velocity projected along assumed local mounts.
    """
    def __init__(self, config=None, seed=7, controller=None):
        self.config = deepcopy(load_config() if config is None else config)
        validate_config(self.config)
        self.trajectory = ReplicaTrajectory(self.config['trajectory'])
        self.m, self.model_xml = build_model(self.config)
        self.d = mujoco.MjData(self.m)
        self.axes = self.config['axes']
        self.qadr = np.array([self.m.joint(a['joint']).qposadr[0] for a in self.axes])
        self.vadr = np.array([self.m.joint(a['joint']).dofadr[0] for a in self.axes])
        self.home = np.deg2rad(self.config['home_joint_deg'])
        self.d.qpos[self.qadr] = self.home
        self.gears = np.array([a['gear_ratio'] for a in self.axes])
        self.signed_gears = self.gears*np.array([a['motor_sign'] for a in self.axes])
        self.kp = np.array([a['kp_motor_Nm_per_rad'] for a in self.axes])
        self.kd = np.array([a['kd_motor_Nm_s_per_rad'] for a in self.axes])
        self.limit = np.array([a['motor_torque_limit_Nm'] for a in self.axes])
        self.max_speed = np.deg2rad(self.config['servo']['speed_motor_deg_s'])
        self.max_acc = np.deg2rad(self.config['servo']['acceleration_motor_deg_s2'])
        self.quantum = np.deg2rad([a['encoder_step_motor_deg'] for a in self.axes])
        self.noise = np.deg2rad([a['encoder_noise_std_motor_deg'] for a in self.axes])
        delays = self.config.get('delays', {})
        dt_ms = 1000.0 * self.m.opt.timestep
        self.obs_delay_steps = int(round(float(delays.get('obs_delay_ms', 0.0)) / dt_ms))
        self.velocity_delay_steps = 0 if delays.get('local_velocity', False) else self.obs_delay_steps
        self.act_delay_steps = int(round(float(delays.get('act_delay_ms', 0.0)) / dt_ms))
        self._obs_queue = deque([(np.zeros(2), np.zeros(2)) for _ in range(self.obs_delay_steps)])
        self._act_queue = deque([np.zeros(2) for _ in range(self.act_delay_steps)])
        self.gyro_bodies = [self.m.body(a['gyro_body']).id for a in self.axes]
        self.gyro_axes = np.array([a['gyro_axis_local'] for a in self.axes])
        self.gyro_bias = np.array([a['gyro_bias_deg_s'] for a in self.axes])
        self.gyro_noise = np.array([a['gyro_noise_std_deg_s'] for a in self.axes])
        self.rng = np.random.default_rng(seed)
        self.seed = seed
        self.command_steps = round(self.trajectory.period/self.m.opt.timestep)
        self.total_steps = len(self.trajectory.phases)*self.command_steps
        self.count = 0
        self.command_index = 0
        self.reference = np.zeros(2)
        self.reference_v = np.zeros(2)
        self.gyro_angles = np.zeros(2)
        self.gyro_rates = np.zeros(2)
        self.motor_q = np.zeros(2)
        self.motor_v = np.zeros(2)
        self.command_deg, self.phase = self.trajectory.sample(0)
        self.controller = controller
        if controller is not None:
            controller.reset()
        self.records = []
        self.step_records = []
        self.saturated_steps = self.contact_steps = 0
        mujoco.mj_forward(self.m, self.d)
        if self.d.ncon:
            raise ValueError('Candidate home pose collides; confirm the physical home with the hardware team')
        for index in range(len(self.trajectory.phases)):
            desired, _ = self.trajectory.sample(index)
            q = self.home+np.deg2rad(desired)*self.gears/self.signed_gears
            for j, value in enumerate(q):
                jid = self.m.joint(self.axes[j]['joint']).id
                if self.m.jnt_limited[jid] and not self.m.jnt_range[jid, 0] <= value <= self.m.jnt_range[jid, 1]:
                    raise ValueError('Notebook targets exceed modeled joint limits; check home, signs and joint mapping')

    def observation(self):
        """Eight values: motor angles, motor velocities, command angles (rad), sin/cos phase.

        This exposes the current cached encoder observation, not hidden tool truth.
        Gyros are logged but not used in this PD controller, as in the notebook.
        """
        return np.r_[self.motor_q, self.motor_v, np.deg2rad(self.command_deg)*self.gears,
                     np.sin(self.phase), np.cos(self.phase)]

    def _sense(self):
        true_q = self.signed_gears*(self.d.qpos[self.qadr]-self.home)
        self.motor_q = true_q+self.rng.normal(0, self.noise)
        quantized = self.quantum > 0
        self.motor_q[quantized] = np.round(self.motor_q[quantized]/self.quantum[quantized])*self.quantum[quantized]
        self.motor_v = self.signed_gears*self.d.qvel[self.vadr]

    def step(self):
        if self.count >= self.total_steps:
            raise StopIteration('Notebook trajectory is complete')
        dt = self.m.opt.timestep
        self._sense()
        at_command = self.count % self.command_steps == 0
        if at_command:
            self.command_index = self.count//self.command_steps
            self.command_deg, self.phase = self.trajectory.sample(self.command_index)
        target = np.deg2rad(self.command_deg)*self.gears
        self.reference, self.reference_v = advance_profile(
            self.reference, self.reference_v, target, self.max_speed, self.max_acc, dt)
        if self.obs_delay_steps > 0:
            self._obs_queue.append((self.motor_q.copy(), self.motor_v.copy()))
            obs_q, obs_v = self._obs_queue.popleft()
            # Local damping can use the latest motor speed while position travels through the queue.
            if self.velocity_delay_steps == 0:
                obs_v = self.motor_v
        else:
            obs_q, obs_v = self.motor_q, self.motor_v
        if self.controller is None:
            request = pd_torque(self.reference, obs_q, obs_v, self.kp, self.kd)
        else:
            request = np.asarray(self.controller.torque(self.reference.copy(), obs_q.copy(),
                                                       obs_v.copy()), dtype=float)
            if request.shape != (2,) or not np.all(np.isfinite(request)):
                raise ValueError('Controller must return two finite motor torques')
        if self.act_delay_steps > 0:
            self._act_queue.append(request.copy())
            applied_req = self._act_queue.popleft()
        else:
            applied_req = request
        self.d.ctrl[:] = np.clip(applied_req, -self.limit, self.limit)
        self.saturated_steps += int(np.any(np.abs(applied_req) > self.limit+1e-12))
        self.contact_steps += int(self.d.ncon > 0)
        actual_deg = np.rad2deg(self.motor_q/self.gears)
        self.step_records.append([*self.command_deg, *actual_deg, *np.rad2deg(self.reference/self.gears),
                                  self.count*dt, *self.d.ctrl])
        if at_command:
            # Match notebook ordering: issue target, read current state without
            # waiting for arrival, then wait for the next command interval.
            self.records.append([*self.command_deg, *np.rad2deg(self.motor_q/self.gears),
                *self.gyro_angles, 0., 0., self.count*dt, np.rad2deg(self.phase),
                *np.rad2deg(self.reference), *np.rad2deg(self.motor_q),
                *np.rad2deg(self.d.qpos[self.qadr]), *self.d.ctrl, *request,
                *self.gyro_rates, *self.d.site('tool_tip').xpos, self.d.ncon])
        mujoco.mj_step(self.m, self.d)
        mujoco.mj_forward(self.m, self.d)
        for i, body in enumerate(self.gyro_bodies):
            velocity = np.zeros(6)
            mujoco.mj_objectVelocity(self.m, self.d, mujoco.mjtObj.mjOBJ_BODY, body, velocity, 1)
            self.gyro_rates[i] = np.rad2deg(np.dot(velocity[:3], self.gyro_axes[i]))
        self.gyro_rates += self.gyro_bias+self.rng.normal(0, self.gyro_noise)
        self.gyro_angles += dt*self.gyro_rates
        self.count += 1
        if not np.all(np.isfinite(self.d.qpos)) or np.max(np.abs(self.d.qvel)) > 200:
            raise RuntimeError('Unstable replica candidate: check gains, limits and physical parameters')
        return self.d.time

    def summary(self):
        rows = np.asarray(self.records)
        errors = rows[:, :2]-rows[:, 2:4]
        rms = np.sqrt(np.mean(errors**2, axis=0))
        return (f'Angular tracking RMS: base {rms[0]:.3f} deg, arm {rms[1]:.3f} deg; '
                f'{len(rows)} command samples; '
                f'limited torque {self.saturated_steps/max(1,self.count):.1%}; '
                f'contact steps {self.contact_steps}')

    def metadata(self):
        from importlib.metadata import version
        xml_path = resolve_xml_path(self.config)
        return {'experiment':'replica_candidate', 'hardware_validated':False,
                'run_label':getattr(self, 'run_label', None),
                'controller': ('pure motor PD; derivative on measured velocity; no compensation'
                               if self.controller is None else self.controller.metadata()),
                'units':{'first_eight_columns':'degrees and placeholder deg/s', 'time':'seconds',
                         'torque':'motor-shaft Nm', 'tool_position':'metres'},
                'config':self.config, 'seed':self.seed, 'mujoco_version':version('mujoco'),
                'geometry_sha256_actual':hashlib.sha256(xml_path.read_bytes()).hexdigest(),
                'generated_xml_sha256':hashlib.sha256(self.model_xml.encode()).hexdigest(),
                'physics_steps':self.count, 'command_samples':len(self.records),
                'contact_steps':self.contact_steps, 'torque_limited_steps':self.saturated_steps,
                'scope':'Logged tracking portion only; initial calibration wait and unlogged return-to-center are omitted.',
                'note':'Synthetic data. Notebook timing replay is exact nominal timing, not measured hardware timing.'}

    def save_plot(self, path):
        """Angular command/encoder comparison and actual tool YZ projection.

        No desired Cartesian curve is fabricated: the notebook specifies angles.
        """
        rows = np.asarray(self.records)
        width, height = 1100, 720
        parts = [f'<svg xmlns="http://www.w3.org/2000/svg" width="{width}" height="{height}" viewBox="0 0 {width} {height}">',
                 '<rect width="100%" height="100%" fill="white"/>',
                 '<g font-family="sans-serif" font-size="13" fill="#222">',
                 '<text x="40" y="25">replica candidate - synthetic data; drive mapping and PD gains unconfirmed</text>']
        def panel(x, y, w, h, points, xmin, xmax, ymin, ymax, color):
            points = np.asarray(points)
            xx = x+w*(points[:, 0]-xmin)/max(xmax-xmin, 1e-9)
            yy = y+h-h*(points[:, 1]-ymin)/max(ymax-ymin, 1e-9)
            coords = ' '.join(f'{a:.2f},{b:.2f}' for a, b in zip(xx, yy))
            return f'<polyline points="{coords}" fill="none" stroke="{color}" stroke-width="1.5"/>'
        tmax = max(rows[-1, 8], self.trajectory.period)
        for i, label in enumerate(['Base angular target / encoder (deg)', 'Arm angular target / encoder (deg)']):
            x, y, w, h = 65, 70+i*210, 900, 145
            values = rows[:, [i, i+2]]
            low, high = values.min(), values.max()
            pad = max(1., .1*(high-low))
            low, high = low-pad, high+pad
            parts += [f'<text x="{x}" y="{y-15}">{label}; orange command, green encoder</text>',
                      f'<path d="M{x} {y}V{y+h}H{x+w}" fill="none" stroke="#999"/>']
            for f in np.linspace(0, 1, 5):
                parts.append(f'<text x="{x-8}" y="{y+h-h*f:.1f}" text-anchor="end">{low+(high-low)*f:.1f}</text>')
                parts.append(f'<text x="{x+w*f:.1f}" y="{y+h+18}" text-anchor="middle">{tmax*f:.2f}</text>')
            for col, color in [(i, '#df8b00'), (i+2, '#008844')]:
                parts.append(panel(x,y,w,h,rows[:, [8,col]],0,tmax,low,high,color))
            parts.append(f'<text x="{x+w+45}" y="{y+h+18}">time (s)</text>')
        x, y, w, h = 65, 500, 330, 150
        yz = rows[:, [23,24]]
        lo, hi = yz.min(axis=0), yz.max(axis=0)
        lo -= np.maximum(.005,.1*(hi-lo)); hi += np.maximum(.005,.1*(hi-lo))
        parts += [f'<text x="{x}" y="{y-15}">Actual tool YZ projection only (m)</text>',
                  f'<path d="M{x} {y}V{y+h}H{x+w}" fill="none" stroke="#999"/>',
                  panel(x,y,w,h,yz,lo[0],hi[0],lo[1],hi[1],'#3366aa')]
        parts += [f'<text x="{x}" y="{y+h+18}">Y: {lo[0]:.3f} to {hi[0]:.3f} m; Z: {lo[1]:.3f} to {hi[1]:.3f} m</text>',
                  '<text x="440" y="510">The notebook specifies angular targets.</text>',
                  '<text x="440" y="535">It does not specify a Cartesian pen-tip infinity path.</text>',
                  '<text x="440" y="560">Zero gyro_speed columns preserve the notebook placeholders.</text>',
                  '<text x="440" y="585">Additional sim_gyro_rate columns contain simulated rates.</text>',
                  '</g></svg>']
        path = Path(path)
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(''.join(parts))
