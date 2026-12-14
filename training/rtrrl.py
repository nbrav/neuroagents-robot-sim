import numpy as np
import torch
from controllers.rtrrl import RTRRLController
from simulation.replica import ReplicaExperiment
from training.task import task_config

def train_rtrrl_epoch(model, config, lr=0.05, lam=1e-4, kd_err=0.15):
    """run CW + CCW native MuJoCo episodes with local RFLO synaptic updates (no BPTT)."""
    losses = []
    with torch.no_grad():
        for direction in ('CW', 'CCW'):
            cfg = task_config(config, direction=direction)
            e = ReplicaExperiment(cfg)
            hidden = model.initial_hidden()
            elig = model.initial_elig()
            sq_err = 0.0
            n_steps = e.total_steps

            # step through ReplicaExperiment directly so obs/act delays match evaluation!
            for _ in range(n_steps):
                dt = e.m.opt.timestep
                e._sense()
                at_command = e.count % e.command_steps == 0
                if at_command:
                    e.command_index = e.count // e.command_steps
                    e.command_deg, e.phase = e.trajectory.sample(e.command_index)
                target = np.deg2rad(e.command_deg) * e.gears
                from controllers.replica_pd import advance_profile
                e.reference, e.reference_v = advance_profile(
                    e.reference, e.reference_v, target, e.max_speed, e.max_acc, dt
                )
                if e.obs_delay_steps > 0:
                    e._obs_queue.append((e.motor_q.copy(), e.motor_v.copy()))
                    obs_q, obs_v = e._obs_queue.popleft()
                else:
                    obs_q, obs_v = e.motor_q, e.motor_v

                ref_t = torch.as_tensor(e.reference, dtype=torch.float64)
                cmd_t = torch.as_tensor(target, dtype=torch.float64)
                pos_t = torch.as_tensor(obs_q, dtype=torch.float64)
                vel_t = torch.as_tensor(obs_v, dtype=torch.float64)
                obs = model.normalize(ref_t, pos_t, vel_t)
                torque, hidden, feat = model(obs, hidden)

                # leaky presynaptic eligibility trace
                elig = (1.0 - model.alpha_e) * elig + model.alpha_e * feat
                # Local delayed sensory tracking error (uses command/reference vs delayed sensor)
                err = (cmd_t - pos_t) / model.angle_scale - kd_err * (vel_t / model.speed_scale)
                credit = err @ model.B.t()
                step_lr = lr / 100.0
                model.W_out.add_(step_lr * (torch.outer(credit, elig) - lam * model.W_out))
                model.b_out.add_(step_lr * credit)

                req = torque.numpy().copy()
                if e.act_delay_steps > 0:
                    e._act_queue.append(req)
                    applied_req = e._act_queue.popleft()
                else:
                    applied_req = req
                import mujoco
                e.d.ctrl[:] = np.clip(applied_req, -e.limit, e.limit)
                mujoco.mj_step(e.m, e.d)
                mujoco.mj_forward(e.m, e.d)
                e.count += 1
                actual = e.signed_gears * (e.d.qpos[e.qadr] - e.home) / e.gears
                true_err = (actual - np.deg2rad(e.command_deg)) / (model.angle_scale.numpy() / e.gears)
                sq_err += float(np.mean(true_err ** 2))
            losses.append(sq_err / n_steps)
    return float(np.mean(losses))

def eval_rtrrl(config, model, initial_offset_deg=(2.0, -1.0)):
    import mujoco
    controller = RTRRLController(model, online=False)
    e = ReplicaExperiment(config, controller=controller)
    e.d.qpos[e.qadr] += np.deg2rad(initial_offset_deg)
    mujoco.mj_forward(e.m, e.d)
    scale = np.deg2rad([max(abs(v) for v in config['trajectory'][k]) for k in ['base_range_deg', 'arm_range_deg']])
    squared = np.zeros(2)
    for _ in range(e.total_steps):
        e.step()
        actual = e.signed_gears * (e.d.qpos[e.qadr] - e.home) / e.gears
        error = actual - np.deg2rad(e.command_deg)
        squared += error * error
    rms = np.rad2deg(np.sqrt(squared / e.total_steps))
    return {
        'rms_error_deg': rms.tolist(),
        'normalized_mse': float(np.mean((np.deg2rad(rms) / scale) ** 2)),
        'contact_steps': e.contact_steps,
    }

def validation_score_rtrrl(model, config):
    results = [eval_rtrrl(task_config(config, direction=d), model) for d in ('CW', 'CCW')]
    score = float(np.mean([r['normalized_mse'] for r in results]))
    if any(r['contact_steps'] for r in results):
        score += 10.0
    return score, results