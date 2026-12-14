from copy import deepcopy
import math
import numpy as np
import mujoco
import torch
from controllers.rtrrl import RTRRLModel, RTRRLController
from controllers.shac import SHACActor, SHACCritic, SHACController
from scenarios.replica import ReplicaTrajectory
from simulation.replica import ReplicaExperiment, load_config
from training.dynamics import NativePlant, step
from training.rtrrl import train_rtrrl_epoch
from training.shac import train_shac_epoch
from training.task import feedback, references, task_config

def main():
    torch.set_num_threads(1)
    torch.manual_seed(7)
    cfg = load_config('configs/arm_2dof.json')
    e = ReplicaExperiment(cfg)
    assert e.m.nq == e.m.nv == e.m.nu == 2

    # verify exact 2-DOF masses: base 95 g (0.095 kg), arm 75 g (0.075 kg)
    base_mass = float(e.m.body('base_yaw').mass[0])
    arm_mass = float(e.m.body('shoulder').mass[0])
    np.testing.assert_allclose(base_mass, 0.095, atol=1e-6)
    np.testing.assert_allclose(arm_mass, 0.075, atol=1e-6)

    # true Lissajous trajectory attains +/-60 and +/-20 deg envelope (within 4-deg grid step)
    traj = ReplicaTrajectory(cfg['trajectory'])
    pts = np.array([traj.sample(i)[0] for i in range(len(traj.phases))])
    np.testing.assert_allclose(np.max(np.abs(pts[:, 0])), 60.0, atol=0.05)
    np.testing.assert_allclose(np.max(np.abs(pts[:, 1])), 20.0, atol=0.05)
    np.testing.assert_allclose(pts[0], [0.0, 0.0], atol=1e-12)

    # FIFO delay buffers shift observations by exact obs_delay_ms
    cfg_d = deepcopy(cfg)
    cfg_d['delays'] = {'obs_delay_ms': 30, 'act_delay_ms': 15}
    ed = ReplicaExperiment(cfg_d)
    assert ed.obs_delay_steps == 30 and ed.act_delay_steps == 15
    for _ in range(50):
        ed.step()
    assert len(ed.step_records) == 50

    # NativePlant + SHAC gradient flow & 1-epoch update
    cfg_fast = task_config(cfg_d, phase_step=12, cycles=1)
    actor = SHACActor.from_config(cfg_fast, hidden_size=16)
    critic = SHACCritic()
    critic_t = SHACCritic()
    critic_t.load_state_dict(critic.state_dict())
    opt_a = torch.optim.Adam(actor.parameters(), lr=1e-3)
    opt_c = torch.optim.Adam(critic.parameters(), lr=1e-3)
    shac_loss = train_shac_epoch(actor, critic, critic_t, cfg_fast, opt_a, opt_c, horizon=16)
    assert math.isfinite(shac_loss)

    # RTRRL local learning without backprop
    rtrrl = RTRRLModel.from_config(cfg_fast, hidden_size=64, tau_e=0.060)
    w_before = rtrrl.W_out.clone()
    rtrrl_loss = train_rtrrl_epoch(rtrrl, cfg_fast, lr=0.05)
    assert math.isfinite(rtrrl_loss)
    assert float((rtrrl.W_out - w_before).abs().max()) > 1e-6

if __name__ == '__main__':
    main()