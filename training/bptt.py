"""Truncated BPTT through the native two-joint MuJoCo transition."""
from copy import deepcopy
import time
import numpy as np
import torch
from controllers.rnn import MotorRNN
from simulation.replica import ReplicaExperiment
from training.dynamics import NativePlant, step
from training.task import task_config, references, feedback, teacher_data, evaluate


def imitate_pd(model, config, updates=150, seed=7):
    """Disclosed optional initialization, not a replacement for tracking-error BPTT."""
    if updates == 0:
        return []
    observations, actions = teacher_data(config)
    generator = np.random.default_rng(seed)
    optimizer = torch.optim.Adam(model.parameters(), lr=.003)
    sequences = []
    for inputs, target in zip(observations, actions):
        x = torch.as_tensor(inputs)
        x = model.normalize(x[:, :2], x[:, 2:4], x[:, 4:6])
        sequences.append((x, torch.as_tensor(target)))
    history = []
    length, batch = 32, 16
    for iteration in range(updates):
        xs, ys = [], []
        for _ in range(batch):
            x, y = sequences[int(generator.integers(len(sequences)))]
            start = int(generator.integers(0, len(x)-length))
            xs.append(x[start:start+length]); ys.append(y[start:start+length])
        xs, ys = torch.stack(xs), torch.stack(ys)
        hidden = model.initial_hidden(batch)
        losses = []
        for i in range(length):
            prediction, hidden = model(xs[:, i], hidden)
            losses.append(((prediction-ys[:, i])/model.torque_limit).square().mean())
        loss = torch.stack(losses).mean()
        optimizer.zero_grad(); loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), 1.)
        optimizer.step()
        history.append(float(loss.detach()))
    return history


def train_epoch(model, config, optimizer, chunk_steps=500, effort_weight=1e-4, change_weight=1e-4):
    totals = []
    for direction in ['CW', 'CCW']:
        cfg = task_config(config, direction=direction)
        e = ReplicaExperiment(cfg)
        refs, commands = references(e)
        plant = NativePlant(cfg)
        state = torch.as_tensor(np.r_[e.d.qpos, e.d.qvel])
        hidden = model.initial_hidden()
        previous = torch.zeros(2, dtype=torch.float64)
        episode_loss = 0.
        for start in range(0, len(refs), chunk_steps):
            state, hidden, previous = state.detach(), hidden.detach(), previous.detach()
            losses = []
            for i in range(start, min(start+chunk_steps, len(refs))):
                position, velocity = feedback(state, e)
                torque, hidden = model(model.normalize(refs[i], position, velocity), hidden)
                state = step(state, torque, plant)
                position_after, _ = feedback(state, e)
                error = ((position_after-commands[i])/model.angle_scale).square().mean()
                effort = (torque/model.torque_limit).square().mean()
                change = ((torque-previous)/model.torque_limit).square().mean()
                losses.append(error+effort_weight*effort+change_weight*change)
                previous = torque
            loss = torch.stack(losses).mean()
            if not torch.isfinite(loss):
                raise RuntimeError('Nonfinite training loss')
            optimizer.zero_grad(); loss.backward()
            norm = torch.nn.utils.clip_grad_norm_(model.parameters(), 1.)
            if not torch.isfinite(norm):
                raise RuntimeError('Nonfinite BPTT gradients')
            optimizer.step()
            episode_loss += float(loss.detach())*len(losses)
        totals.append(episode_loss/len(refs))
    return float(np.mean(totals))


def validation_score(model, config):
    # Perturbed initial posture is excluded from gradient rollouts and warm-up.
    results = [evaluate(task_config(config, direction=d), model, initial_offset_deg=(2., -1.))
               for d in ['CW', 'CCW']]
    score = float(np.mean([r['normalized_mse'] for r in results]))
    if any(r['contact_steps'] for r in results):
        score += 10.
    return score, results
