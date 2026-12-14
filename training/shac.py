from copy import deepcopy
import numpy as np
import torch
import torch.nn.functional as F
from controllers.shac import SHACActor, SHACCritic, SHACController
from simulation.replica import ReplicaExperiment
from training.dynamics import NativePlant, step
from training.task import task_config, references, feedback, teacher_data

def _critic_features(actor, state, cmd_t, ref_t, prev_torque, experiment):
    """privileged training-only critic state: [cmd, ref, true_q, true_v, prev_torque] (10 dims)."""
    pos, vel = feedback(state, experiment)
    return torch.cat([
        cmd_t / actor.angle_scale,
        ref_t / actor.angle_scale,
        pos / actor.angle_scale,
        vel / actor.speed_scale,
        prev_torque / actor.torque_limit,
    ], dim=-1)

def _eval_shac(config, actor, initial_offset_deg=(2.0, -1.0)):
    import mujoco
    controller = SHACController(actor)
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

def imitate_pd_shac(actor, config, updates=150, seed=7):
    if updates <= 0:
        return []
    observations, actions = teacher_data(config)
    rng = np.random.default_rng(seed)
    optimizer = torch.optim.Adam(actor.parameters(), lr=0.003)
    sequences = []
    for inputs, target in zip(observations, actions):
        x = torch.as_tensor(inputs, dtype=torch.float64)
        x = actor.normalize(x[:, :2], x[:, 2:4], x[:, 4:6])
        sequences.append((x, torch.as_tensor(target, dtype=torch.float64)))
    history = []
    length, batch = 32, 16
    for _ in range(updates):
        xs, ys = [], []
        for _ in range(batch):
            x, y = sequences[int(rng.integers(len(sequences)))]
            start = int(rng.integers(0, len(x) - length))
            xs.append(x[start:start + length])
            ys.append(y[start:start + length])
        xs, ys = torch.stack(xs), torch.stack(ys)
        hidden = actor.initial_hidden(batch)
        losses = []
        for i in range(length):
            pred, hidden = actor(xs[:, i], hidden)
            losses.append(((pred - ys[:, i]) / actor.torque_limit).square().mean())
        loss = torch.stack(losses).mean()
        optimizer.zero_grad()
        loss.backward()
        torch.nn.utils.clip_grad_norm_(actor.parameters(), 1.0)
        optimizer.step()
        history.append(float(loss.detach()))
    return history

def pretrain_critic_shac(actor, critic, critic_target, config, opt_critic, gamma=0.96, lam=0.95, effort_weight=1e-4, change_weight=1e-4, updates=80,):
    """fit value critic on a warm-started rollout before Epoch 1 so actor never chases random V(s)."""
    feats_list, targets_list = [], []
    with torch.no_grad():
        for direction in ('CW', 'CCW'):
            cfg = task_config(config, direction=direction)
            e = ReplicaExperiment(cfg)
            refs, commands = references(e)
            plant = NativePlant(cfg)
            state = torch.as_tensor(np.r_[e.d.qpos, e.d.qvel], dtype=torch.float64)
            hidden = actor.initial_hidden()
            previous = torch.zeros(2, dtype=torch.float64)
            obs_queue = [(torch.zeros(2, dtype=torch.float64), torch.zeros(2, dtype=torch.float64)) for _ in range(e.obs_delay_steps)]
            act_queue = [torch.zeros(2, dtype=torch.float64) for _ in range(e.act_delay_steps)]
            feats, costs = [], []
            for i in range(len(refs)):
                pos_t, vel_t = feedback(state, e)
                if e.obs_delay_steps > 0:
                    obs_queue.append((pos_t, vel_t))
                    oq, ov = obs_queue.pop(0)
                else:
                    oq, ov = pos_t, vel_t
                feats.append(_critic_features(actor, state, commands[i], refs[i], previous, e))
                torque, hidden = actor(actor.normalize(refs[i], oq, ov), hidden)
                if e.act_delay_steps > 0:
                    act_queue.append(torque)
                    applied = act_queue.pop(0)
                else:
                    applied = torque
                state = step(state, applied, plant)
                pa, _ = feedback(state, e)
                c = ((pa - commands[i]) / actor.angle_scale).square().mean() + effort_weight * (
                    applied / actor.torque_limit).square().mean() + change_weight * (
                    (applied - previous) / actor.torque_limit).square().mean()
                costs.append(c)
                previous = applied
            costs_t = torch.stack(costs)
            # monte-carlo / discounted return-to-go initialization
            ret = torch.zeros_like(costs_t)
            running = torch.zeros((), dtype=torch.float64)
            for k in reversed(range(len(costs_t))):
                running = costs_t[k] + gamma * running
                ret[k] = running
            feats_list.append(torch.stack(feats))
            targets_list.append(ret)
    all_f = torch.cat(feats_list, dim=0)
    all_t = torch.cat(targets_list, dim=0)
    for _ in range(updates):
        idx = torch.randperm(len(all_f))[:min(1024, len(all_f))]
        loss = F.mse_loss(critic(all_f[idx]), all_t[idx])
        opt_critic.zero_grad()
        loss.backward()
        torch.nn.utils.clip_grad_norm_(critic.parameters(), 1.0)
        opt_critic.step()
    critic_target.load_state_dict(critic.state_dict())

def train_shac_epoch(actor, critic, critic_target, config, opt_actor, opt_critic, horizon=32, gamma=0.96, lam=0.95, tau=0.2, effort_weight=1e-4, change_weight=1e-4, critic_updates=48):
    totals = []
    for direction in ('CW', 'CCW'):
        cfg = task_config(config, direction=direction)
        e = ReplicaExperiment(cfg)
        refs, commands = references(e)
        plant = NativePlant(cfg)
        state = torch.as_tensor(np.r_[e.d.qpos, e.d.qvel], dtype=torch.float64)
        hidden = actor.initial_hidden()
        previous = torch.zeros(2, dtype=torch.float64)
        obs_queue = [(torch.zeros(2, dtype=torch.float64), torch.zeros(2, dtype=torch.float64)) for _ in range(e.obs_delay_steps)]
        act_queue = [torch.zeros(2, dtype=torch.float64) for _ in range(e.act_delay_steps)]

        traj_feats = []
        traj_costs = []
        episode_loss = 0.0
        n_steps = len(refs)

        for start in range(0, n_steps, horizon):
            state = state.detach()
            hidden = hidden.detach()
            previous = previous.detach()
            obs_queue = [(q.detach(), v.detach()) for q, v in obs_queue]
            act_queue = [u.detach() for u in act_queue]
            disc = 1.0
            window_cost = torch.zeros((), dtype=torch.float64)
            end = min(start + horizon, n_steps)
            for i in range(start, end):
                pos_true, vel_true = feedback(state, e)
                if e.obs_delay_steps > 0:
                    obs_queue.append((pos_true, vel_true))
                    obs_q, obs_v = obs_queue.pop(0)
                else:
                    obs_q, obs_v = pos_true, vel_true

                c_feat = _critic_features(actor, state, commands[i], refs[i], previous, e)
                traj_feats.append(c_feat.detach())
                torque, hidden = actor(actor.normalize(refs[i], obs_q, obs_v), hidden)
                if e.act_delay_steps > 0:
                    act_queue.append(torque)
                    applied = act_queue.pop(0)
                else:
                    applied = torque

                state = step(state, applied, plant)
                pos_after, _ = feedback(state, e)
                err = ((pos_after - commands[i]) / actor.angle_scale).square().mean()
                eff = (applied / actor.torque_limit).square().mean()
                chg = ((applied - previous) / actor.torque_limit).square().mean()
                step_cost = err + effort_weight * eff + change_weight * chg
                traj_costs.append(step_cost.detach())
                window_cost = window_cost + disc * step_cost
                disc *= gamma
                previous = applied

            last_idx = end - 1
            term_feat = _critic_features(actor, state, commands[last_idx], refs[last_idx], previous, e)
            v_term = critic_target(term_feat)
            actor_loss = (window_cost + disc * v_term) / (end - start)
            if not torch.isfinite(actor_loss):
                raise RuntimeError('Nonfinite SHAC actor loss')
            opt_actor.zero_grad()
            actor_loss.backward()
            norm = torch.nn.utils.clip_grad_norm_(actor.parameters(), 1.0)
            if not torch.isfinite(norm):
                raise RuntimeError('Nonfinite SHAC actor gradients')
            opt_actor.step()
            episode_loss += float(window_cost.detach())
        # fit value critic using TD(lambda) cost-to-go targets over the full cycle
        with torch.no_grad():
            feats_t = torch.stack(traj_feats, dim=0)
            costs_t = torch.stack(traj_costs, dim=0)
            v_all = critic_target(feats_t)
            nxt = critic_target(_critic_features(actor, state.detach(), commands[-1], refs[-1], previous.detach(), e))
            targets = torch.zeros_like(costs_t)
            gae = torch.zeros((), dtype=torch.float64)
            for k in reversed(range(len(costs_t))):
                delta = costs_t[k] + gamma * nxt - v_all[k]
                gae = delta + gamma * lam * gae
                targets[k] = gae + v_all[k]
                nxt = v_all[k]

        for _ in range(critic_updates):
            idx = torch.randperm(len(feats_t))[:min(1024, len(feats_t))]
            pred_v = critic(feats_t[idx])
            c_loss = F.mse_loss(pred_v, targets[idx])
            opt_critic.zero_grad()
            c_loss.backward()
            torch.nn.utils.clip_grad_norm_(critic.parameters(), 1.0)
            opt_critic.step()

        with torch.no_grad():
            for p, pt in zip(critic.parameters(), critic_target.parameters()):
                pt.mul_(1.0 - tau).add_(tau * p)

        totals.append(episode_loss / n_steps)
    return float(np.mean(totals))

def validation_score_shac(actor, config):
    results = [_eval_shac(task_config(config, direction=d), actor) for d in ('CW', 'CCW')]
    score = float(np.mean([r['normalized_mse'] for r in results]))
    if any(r['contact_steps'] for r in results):
        score += 10.0
    return score, results