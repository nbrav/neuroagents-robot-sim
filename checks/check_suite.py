"""Measured masses/lengths, kinematics, protocol grid and tracking statistics."""
from copy import deepcopy
import hashlib
import numpy as np
import mujoco
from simulation.replica import load_config, ReplicaExperiment
from simulation.tracking_statistics import tracking_statistics
from scenarios.presets import apply_preset, set_timing
from robot_models import ARM_XML, plant_signature
from robot_models.replica import build_model


def main():
    config = load_config()
    e = ReplicaExperiment(config)
    assert e.m.nq == e.m.nv == e.m.nu == 2
    np.testing.assert_allclose(e.m.body_mass[[e.m.body('base_yaw').id,e.m.body('shoulder').id]], [.095,.075],atol=1e-12)
    g=config['geometry']
    def expected(q, geometry):
        a=np.deg2rad(geometry['lower_inclination_deg'])
        end=np.array([-np.sin(a),0,np.cos(a)])*geometry['base_length_m']
        pitch=np.deg2rad(geometry['nominal_arm_pitch_deg'])+q[1]
        tip=np.array([geometry['arm_length_m'],0,0])+geometry['tool_offset_m']
        rotation=np.array([[np.cos(pitch),0,-np.sin(pitch)],[0,1,0],[np.sin(pitch),0,np.cos(pitch)]])
        local=end+rotation@tip
        yaw=np.array([[np.cos(q[0]),-np.sin(q[0]),0],[np.sin(q[0]),np.cos(q[0]),0],[0,0,1]])
        return yaw@local+np.array([0,0,geometry['mount_height_m']])
    np.testing.assert_allclose(e.d.site('tool_tip').xpos, expected([0,0],g),atol=1e-12)
    # Detailed visuals must not introduce fictitious masses or extra control axes.
    visual=np.flatnonzero(e.m.geom_group==1)
    assert len(visual)>150
    assert np.all(e.m.geom_contype[visual]==0) and np.all(e.m.geom_conaffinity[visual]==0)
    np.testing.assert_allclose(e.m.body_mass.sum(),.170,atol=1e-12)
    rng = np.random.default_rng(11)
    for q in rng.uniform(-.5,.5,(20,2)):
        e.d.qpos[:]=q;mujoco.mj_forward(e.m,e.d)
        np.testing.assert_allclose(e.d.site('tool_tip').xpos,expected(q,g),atol=1e-12)
    changed=deepcopy(config);changed['geometry']['arm_length_m']=.3
    m,_=build_model(changed);d=mujoco.MjData(m);mujoco.mj_forward(m,d)
    np.testing.assert_allclose(d.site('tool_tip').xpos,expected([0,0],changed['geometry']),atol=1e-12)
    for key in ['base_length_m','arm_mass_kg']:
        bad=deepcopy(config);bad['geometry'][key]=-1
        try: build_model(bad)
        except ValueError: pass
        else: raise AssertionError('Negative geometry accepted')
    # Keep the target cycle duration fixed while varying the command grid.
    for period, step in [(30, 2), (45, 3), (60, 4)]:
        cfg = apply_preset(config, '40_15_step2', period)
        set_timing(cfg, 30, 5400)
        assert cfg['trajectory']['phase_step_deg'] == step
        exp = ReplicaExperiment(cfg)
        assert exp.obs_delay_steps == 30 and exp.command_steps == period
        assert exp.total_steps - exp.command_steps == cfg['trajectory']['cycles'] * 5400

    # Verify what the controller actually receives, independently of the logger.
    class Probe:
        def reset(self):
            self.inputs = []

        def torque(self, reference, position, velocity):
            self.inputs.append(np.r_[position, velocity])
            return np.array([.02, .03])

    probe = Probe()
    measured = []
    exp = ReplicaExperiment(cfg, controller=probe)
    for _ in range(100):
        exp.step()
        measured.append(exp.observation()[:4])
    np.testing.assert_array_equal(probe.inputs[:30], np.zeros((30, 4)))
    np.testing.assert_array_equal(probe.inputs[30:], measured[:-30])
    assert np.any(np.asarray(measured) != 0)
    local = deepcopy(cfg)
    local['delays']['local_velocity'] = True
    exp = ReplicaExperiment(local, controller=probe)
    for _ in range(100):
        exp.step()
    # The probe outputs constant torques, so both trials have identical sensor data.
    observed = np.asarray(probe.inputs)
    np.testing.assert_array_equal(observed[:30, :2], np.zeros((30, 2)))
    np.testing.assert_array_equal(observed[30:, :2], np.asarray(measured)[:-30, :2])
    np.testing.assert_array_equal(observed[:, 2:], np.asarray(measured)[:, 2:])
    for delay, loop in [(-1, 5400), (0.5, 5400), (0, 5000)]:
        invalid = deepcopy(cfg)
        try:
            set_timing(invalid, delay, loop)
            ReplicaExperiment(invalid)
        except ValueError:
            pass
        else:
            raise AssertionError('Invalid timing accepted')
    conditions=set()
    for preset in config['protocol']['presets']:
        for period in [30,45,60]:
            for direction in ['CW','CCW']:
                cfg=apply_preset(config,preset['id'],period)
                cfg['trajectory'].update(direction=direction,cycles=1)
                run=ReplicaExperiment(cfg)
                assert np.isclose(run.trajectory.period,period/1000)
                np.testing.assert_array_equal(run.max_speed,np.deg2rad(preset['speed_deg_s']))
                for _ in range(run.total_steps):run.step()
                assert len(run.records)==(91 if preset['phase_step_deg']==4 else 181)
                assert run.contact_steps==0
                assert np.all(np.isfinite(run.records))
                assert np.max(np.abs(np.array(run.records)[:,16:18])-run.limit)<1e-12
                assert run.metadata()['hardware_validated'] is False
                conditions.add((preset['id'],period,direction))
    assert len(conditions)==18
    joint=apply_preset(config,'40_15_step2',speed_basis='joint')
    np.testing.assert_array_equal(joint['servo']['speed_motor_deg_s'],[300,240])
    # Exact source-formula equivalence, including separate per-axis trimming.
    target=rng.normal(size=(100,2));real=target+rng.normal(size=(100,2))
    rows=np.c_[target,real];stats=tracking_statistics([rows],.03)
    for i,name in enumerate(['x','y']):
        err=real[:,i]-target[:,i];kept=err[np.abs(err)<=np.percentile(np.abs(err),95)]
        assert np.isclose(stats[name]['rmse_deg'],np.sqrt(np.mean(err**2)))
        assert np.isclose(stats[name]['rmse_lowest_error_95pct_deg'],np.sqrt(np.mean(kept**2)))
        assert np.isclose(stats[name]['max_abs_error_deg'],np.max(np.abs(err)))
    signal=np.zeros(80);signal[20:40]=rng.normal(size=20)
    delayed=np.r_[np.zeros(3),signal[:-3]]
    s=tracking_statistics([np.c_[signal,signal,delayed,delayed]],.045)
    assert s['x']['mean_lag_steps']==3 and np.isclose(s['x']['mean_lag_ms'],135)
    s=tracking_statistics([np.zeros((10,4))],.03)
    assert s['x']['mean_lag_steps'] is None
    assert plant_signature(config) != plant_signature(changed)
    assert hashlib.sha256(ARM_XML.read_bytes()).hexdigest() == config['sources']['geometry']['sha256']
    assert tracking_statistics([np.zeros((1,4))],.03)['x']['mean_lag_ms'] is None
    print('PASS: video-guided assembly, measured masses, analytic FK, all 18 conditions, speed units, torque/contact bounds, trimmed RMSE and lag sign')


if __name__=='__main__':main()
