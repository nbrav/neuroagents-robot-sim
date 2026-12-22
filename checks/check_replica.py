"""Source protocol, motor/output units, PD and reproducibility checks."""
from copy import deepcopy
import math
import mujoco
import numpy as np
from controllers.replica_pd import pd_torque, advance_profile
from scenarios.replica import ReplicaTrajectory, relative_speed
from simulation.replica import ReplicaExperiment, load_config, FIELDS


def main():
    config = load_config()
    path = ReplicaTrajectory(config['trajectory'])
    assert len(path.phases) == 451
    assert np.isclose(relative_speed(config['trajectory']), 1.0)
    assert np.isclose(360 / config['trajectory']['phase_step_deg'] * path.period, 5.4)
    # The notebook holds the last point for one more command interval.
    assert np.isclose(path.duration, 27.060)
    for i, phase in enumerate(path.phases):
        t = math.radians(phase)
        x = math.cos(t)/(1+math.sin(t)**2)
        y = math.sin(t)*math.cos(t)/(1+math.sin(t)**2)
        np.testing.assert_allclose(path.sample(i)[0], [60*x,40*y], atol=1e-12)
    actual = np.array([path.sample(i)[0] for i in range(len(path.phases))])
    assert np.max(np.abs(actual[:,1])) < 14.143  # Code's ±20 labels are not attained.
    reverse = ReplicaTrajectory(dict(config['trajectory'], direction='CCW'))
    np.testing.assert_array_equal(reverse.phases, path.phases[::-1])
    for i in range(len(path.phases)):
        np.testing.assert_allclose(reverse.sample(i)[0],path.sample(len(path.phases)-1-i)[0],atol=1e-12)

    e = ReplicaExperiment(config)
    np.testing.assert_allclose(e.kp, [.18, .18])
    np.testing.assert_allclose(e.kd, [.012, .012])
    assert e.obs_delay_steps == e.velocity_delay_steps == 0
    e.d.ctrl[:] = [.05, .1]
    mujoco.mj_forward(e.m, e.d)
    np.testing.assert_allclose(e.d.qfrc_actuator[e.vadr], e.signed_gears * e.d.ctrl, atol=1e-12)
    np.testing.assert_array_equal(pd_torque(np.ones(2),np.ones(2),np.zeros(2),np.ones(2),np.ones(2)),np.zeros(2))
    p,v = np.zeros(2),np.zeros(2)
    for _ in range(500):
        pnew,vnew = advance_profile(p,v,np.ones(2),np.ones(2),np.ones(2)*2,.001)
        assert np.max(np.abs(vnew)) <= 1+1e-10
        assert np.max(np.abs(vnew-v)) <= .002+1e-10
        p,v=pnew,vnew
    for bad in [dict(physics_timestep_s=.007),dict(home_joint_deg=[float('nan')]*2), dict(home_joint_deg=[0])]:
        cfg=deepcopy(config);cfg.update(bad)
        try:
            ReplicaExperiment(cfg)
        except ValueError:
            pass
        else:
            raise AssertionError('Invalid configuration accepted')

    for direction in ['CW','CCW']:
        cfg=deepcopy(config);cfg['trajectory']['direction']=direction
        e=ReplicaExperiment(cfg,7)
        for _ in range(e.total_steps):e.step()
        rows=np.asarray(e.records)
        assert rows.shape == (451,len(FIELDS))
        assert np.all(np.isfinite(rows))
        np.testing.assert_allclose(np.diff(rows[:,8]),.060,atol=1e-12)
        np.testing.assert_array_equal(rows[:,6:8],np.zeros((451,2)))
        assert np.all(np.abs(rows[:,16:18]) <= e.limit+1e-12)
        assert e.contact_steps == 0
        assert e.metadata()['hardware_validated'] is False
        print(direction,e.summary())
    cfg=deepcopy(config)
    for axis in cfg['axes']:
        axis['encoder_noise_std_motor_deg']=.1
        axis['gyro_noise_std_deg_s']=.1
    a,b,c=(ReplicaExperiment(cfg,seed) for seed in [7,7,8])
    for _ in range(1000):
        a.step();b.step();c.step()
    np.testing.assert_array_equal(a.records,b.records)
    assert not np.array_equal(a.records,c.records)
    before=a.observation();np.testing.assert_array_equal(before,a.observation())
    assert before.shape == (8,)
    print('PASS: default loop timing and PD gains, motor gearing, pure PD, bounds, both directions and seeded sensors')


if __name__ == '__main__':
    main()
