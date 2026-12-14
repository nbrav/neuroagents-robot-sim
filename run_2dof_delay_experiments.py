"""Week 6-7 2-DOF MuJoCo experiment suite: PD, BPTT-RNN, SHAC, and RTRRL across Lissajous presets & delays."""
import argparse
from copy import deepcopy
import csv
import json
from pathlib import Path
import time
import numpy as np
import torch
from controllers.rnn import MotorRNN, RNNController, save_checkpoint
from controllers.rtrrl import RTRRLModel, RTRRLController, save_rtrrl_checkpoint
from controllers.shac import SHACActor, SHACCritic, SHACController, save_shac_checkpoint
from simulation.replica import ReplicaExperiment, load_config
from training.bptt import imitate_pd, train_epoch, validation_score
from training.rtrrl import train_rtrrl_epoch, validation_score_rtrrl
from training.shac import imitate_pd_shac, pretrain_critic_shac, train_shac_epoch, validation_score_shac
from training.task import task_config


PRESETS = [
    {'name': '60_20_step4', 'base_range_deg': [-60, 60], 'arm_range_deg': [-20, 20], 'phase_step_deg': 4, 'speed': [180, 80]},
    {'name': '40_15_step2', 'base_range_deg': [-40, 40], 'arm_range_deg': [-15, 15], 'phase_step_deg': 2, 'speed': [100, 80]},
    {'name': '30_10_step2', 'base_range_deg': [-30, 30], 'arm_range_deg': [-10, 10], 'phase_step_deg': 2, 'speed': [100, 80]},
]


def compute_teammate_stats(step_rows, cycle_steps, sample_period_s, dt=0.001):
    """Compute exact teammate (@nbrav) metrics + 1ms cross-correlation delay on steady cycles."""
    rows = np.asarray(step_rows, dtype=float)
    # Use steady cycles (skip startup cycle 0 if >= 2 cycles exist)
    steady = rows[cycle_steps:] if len(rows) > cycle_steps else rows
    ideal_x, ideal_y = steady[:, 0], steady[:, 1]
    real_x, real_y = steady[:, 2], steady[:, 3]
    ctrl = steady[:, 7:9]

    err_x = np.abs(real_x - ideal_x)
    err_y = np.abs(real_y - ideal_y)

    rmse_x = float(np.sqrt(np.mean((real_x - ideal_x) ** 2)))
    rmse_y = float(np.sqrt(np.mean((real_y - ideal_y) ** 2)))

    # Teammate's exact 95th-percentile trimmed RMSE formula
    mask_x = err_x <= np.percentile(err_x, 95)
    mask_y = err_y <= np.percentile(err_y, 95)
    rmse_x_95trim = float(np.sqrt(np.mean((real_x[mask_x] - ideal_x[mask_x]) ** 2)))
    rmse_y_95trim = float(np.sqrt(np.mean((real_y[mask_y] - ideal_y[mask_y]) ** 2)))

    # Per-cycle RMSE for true 95% confidence interval (mean +/- 1.96 * SEM across cycles)
    n_cyc = max(1, len(steady) // cycle_steps)
    cyc_x, cyc_y = [], []
    for c in range(n_cyc):
        sl = steady[c * cycle_steps:(c + 1) * cycle_steps]
        if len(sl) > 0:
            cyc_x.append(np.sqrt(np.mean((sl[:, 2] - sl[:, 0]) ** 2)))
            cyc_y.append(np.sqrt(np.mean((sl[:, 3] - sl[:, 1]) ** 2)))
    ci95_x = float(1.96 * np.std(cyc_x, ddof=1) / np.sqrt(len(cyc_x))) if len(cyc_x) > 1 else 0.0
    ci95_y = float(1.96 * np.std(cyc_y, ddof=1) / np.sqrt(len(cyc_y))) if len(cyc_y) > 1 else 0.0

    max_err_x = float(np.max(err_x))
    max_err_y = float(np.max(err_y))

    # Exact teammate np.correlate lag formula via O(N log N) FFT (identical to mode='full')
    def _xcorr_lag(a, b):
        n = len(a)
        n_fft = 1 << (2 * n - 1).bit_length()
        cc = np.fft.irfft(np.fft.rfft(a, n=n_fft) * np.conj(np.fft.rfft(b, n=n_fft)), n=n_fft)
        # Reorder into lags [-(n-1), ..., 0, ..., +(n-1)] matching np.correlate(a, b, mode='full')
        cc_full = np.concatenate([cc[-(n - 1):], cc[:n]])
        return int(np.arange(-n + 1, n)[np.argmax(cc_full)])

    ic_x = ideal_x - ideal_x.mean()
    mc_x = real_x - real_x.mean()
    lag_steps_x = _xcorr_lag(mc_x, ic_x)

    ic_y = ideal_y - ideal_y.mean()
    mc_y = real_y - real_y.mean()
    lag_steps_y = _xcorr_lag(mc_y, ic_y)

    cmd_ms = sample_period_s * 1000.0
    return {
        'rmse_x_deg': round(rmse_x, 4),
        'rmse_y_deg': round(rmse_y, 4),
        'rmse_x_95trim_deg': round(rmse_x_95trim, 4),
        'rmse_y_95trim_deg': round(rmse_y_95trim, 4),
        'rmse_x_ci95_deg': round(ci95_x, 4),
        'rmse_y_ci95_deg': round(ci95_y, 4),
        'max_err_x_deg': round(max_err_x, 4),
        'max_err_y_deg': round(max_err_y, 4),
        'delay_x_ms': round(lag_steps_x * dt * 1000.0, 2),
        'delay_y_ms': round(lag_steps_y * dt * 1000.0, 2),
        'delay_x_cmd_steps': round(lag_steps_x * dt * 1000.0 / cmd_ms, 3),
        'delay_y_cmd_steps': round(lag_steps_y * dt * 1000.0 / cmd_ms, 3),
        'torque_rms_Nm': [round(float(v), 5) for v in np.sqrt(np.mean(ctrl ** 2, axis=0))],
    }


def make_cfg(base_cfg, preset, sample_ms, delay_ms, direction, cycles):
    cfg = deepcopy(base_cfg)
    cfg['trajectory']['base_range_deg'] = preset['base_range_deg']
    cfg['trajectory']['arm_range_deg'] = preset['arm_range_deg']
    cfg['trajectory']['phase_step_deg'] = preset['phase_step_deg']
    cfg['trajectory']['sample_period_s'] = sample_ms / 1000.0
    cfg['trajectory']['direction'] = direction
    cfg['trajectory']['cycles'] = cycles
    cfg['servo']['speed_motor_deg_s'] = preset['speed']
    cfg['delays'] = {'obs_delay_ms': delay_ms, 'act_delay_ms': 0}
    return cfg


def train_models(base_cfg, out_dir, epochs=8, seed=7):
    """Train BPTT-RNN, SHAC, and RTRRL on the 2-DOF arm at nominal speed (step=2, 45ms, 0ms delay)."""
    train_cfg = deepcopy(base_cfg)
    train_cfg['trajectory']['phase_step_deg'] = 2
    train_cfg['trajectory']['cycles'] = 1
    train_cfg['trajectory']['sample_period_s'] = 0.045
    train_cfg['delays'] = {'obs_delay_ms': 0, 'act_delay_ms': 0}

    # 1. BPTT-RNN (500-step truncated BPTT baseline from repo)
    bptt = MotorRNN.from_config(train_cfg, hidden_size=32)
    imitate_pd(bptt, train_cfg, updates=100, seed=seed)
    opt_bptt = torch.optim.Adam(bptt.parameters(), lr=1e-3)
    best_bptt_score, _ = validation_score(bptt, train_cfg)
    best_bptt_state = deepcopy(bptt.state_dict())
    t0 = time.perf_counter()
    for ep in range(1, epochs + 1):
        loss = train_epoch(bptt, train_cfg, opt_bptt, chunk_steps=500)
        sc, _ = validation_score(bptt, train_cfg)
        if sc < best_bptt_score:
            best_bptt_score = sc
            best_bptt_state = deepcopy(bptt.state_dict())
        print(f'[BPTT ] ep={ep:02d} loss={loss:.5f} val={sc:.5f} best={best_bptt_score:.5f}', flush=True)
    bptt.load_state_dict(best_bptt_state)
    bptt.eval()
    save_checkpoint(out_dir / 'bptt_best.pt', bptt, train_cfg, {'epochs': epochs, 'val': best_bptt_score})
    bptt_time = time.perf_counter() - t0

    # 2. SHAC (Xu+22: 64-step short horizon + asymmetric non-negative TD(lambda) value critic)
    actor = SHACActor.from_config(train_cfg, hidden_size=32)
    critic = SHACCritic()
    critic_t = SHACCritic()
    critic_t.load_state_dict(critic.state_dict())
    imitate_pd_shac(actor, train_cfg, updates=200, seed=seed)
    opt_a = torch.optim.Adam(actor.parameters(), lr=1e-3)
    opt_c = torch.optim.Adam(critic.parameters(), lr=1e-3)
    pretrain_critic_shac(actor, critic, critic_t, train_cfg, opt_c, gamma=0.90, updates=80)
    best_shac_score, _ = validation_score_shac(actor, train_cfg)
    best_shac_state = deepcopy(actor.state_dict())
    t0 = time.perf_counter()
    for ep in range(1, epochs + 1):
        loss = train_shac_epoch(actor, critic, critic_t, train_cfg, opt_a, opt_c, horizon=64, gamma=0.90, critic_updates=64)
        sc, _ = validation_score_shac(actor, train_cfg)
        if sc < best_shac_score:
            best_shac_score = sc
            best_shac_state = deepcopy(actor.state_dict())
        print(f'[SHAC ] ep={ep:02d} loss={loss:.5f} val={sc:.5f} best={best_shac_score:.5f}', flush=True)
    actor.load_state_dict(best_shac_state)
    actor.eval()
    save_shac_checkpoint(out_dir / 'shac_best.pt', actor, train_cfg, {'epochs': epochs, 'horizon': 64, 'gamma': 0.90, 'val': best_shac_score}, critic)
    shac_time = time.perf_counter() - t0

    # 3. RTRRL / RFLO (Murray 2019: sparse reservoir + 60 ms leaky trace + random feedback B)
    rtrrl = RTRRLModel.from_config(train_cfg, hidden_size=128, tau_r=0.020, tau_e=0.060, seed=seed)
    best_rtrrl_score, _ = validation_score_rtrrl(rtrrl, train_cfg)
    best_rtrrl_state = deepcopy(rtrrl.state_dict())
    t0 = time.perf_counter()
    for ep in range(1, epochs + 1):
        loss = train_rtrrl_epoch(rtrrl, train_cfg, lr=0.08)
        sc, _ = validation_score_rtrrl(rtrrl, train_cfg)
        if sc < best_rtrrl_score:
            best_rtrrl_score = sc
            best_rtrrl_state = deepcopy(rtrrl.state_dict())
        print(f'[RTRRL] ep={ep:02d} loss={loss:.5f} val={sc:.5f} best={best_rtrrl_score:.5f}', flush=True)
    rtrrl.load_state_dict(best_rtrrl_state)
    rtrrl.eval()
    save_rtrrl_checkpoint(out_dir / 'rtrrl_best.pt', rtrrl, train_cfg, {'epochs': epochs, 'tau_e': 0.060, 'val': best_rtrrl_score})
    rtrrl_time = time.perf_counter() - t0

    return {'bptt': bptt, 'shac': actor, 'rtrrl': rtrrl}, {
        'bptt_s': round(bptt_time, 2),
        'shac_s': round(shac_time, 2),
        'rtrrl_s': round(rtrrl_time, 2),
        'bptt_val': round(best_bptt_score, 6),
        'shac_val': round(best_shac_score, 6),
        'rtrrl_val': round(best_rtrrl_score, 6),
    }


def make_controller(name, models, delay_ms):
    if name == 'PD':
        return None
    if name == 'BPTT':
        return RNNController(models['bptt'])
    if name == 'SHAC':
        return SHACController(models['shac'])
    if name == 'RTRRL_frozen':
        return RTRRLController(deepcopy(models['rtrrl']), online=False)
    if name == 'RTRRL_online':
        return RTRRLController(deepcopy(models['rtrrl']), online=True, lr=0.0004)
    raise ValueError(name)


def load_trained_models(ckpt_dir, base_cfg):
    from controllers.rnn import load_checkpoint
    from controllers.shac import load_shac_checkpoint
    from controllers.rtrrl import load_rtrrl_checkpoint
    bptt, b_ck = load_checkpoint(ckpt_dir / 'bptt_best.pt', None)
    shac, s_ck = load_shac_checkpoint(ckpt_dir / 'shac_best.pt', None)
    rtrrl, r_ck = load_rtrrl_checkpoint(ckpt_dir / 'rtrrl_best.pt', None)
    return {'bptt': bptt, 'shac': shac, 'rtrrl': rtrrl}, {
        'reused_from': str(ckpt_dir),
        'bptt_val': b_ck.get('training', {}).get('val'),
        'shac_val': s_ck.get('training', {}).get('val'),
        'rtrrl_val': r_ck.get('training', {}).get('val'),
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--config', type=Path, default=Path('configs/arm_2dof.json'))
    parser.add_argument('--output', type=Path, default=Path('results/runs/arm2dof_delay_sweep'))
    parser.add_argument('--reuse-dir', type=Path, default=None, help='Reuse bptt_best.pt, shac_best.pt, rtrrl_best.pt')
    parser.add_argument('--epochs', type=int, default=8)
    parser.add_argument('--cycles', type=int, default=3)
    parser.add_argument('--sample-periods', type=int, nargs='+', default=[45, 30, 60])
    parser.add_argument('--seed', type=int, default=7)
    args = parser.parse_args()

    torch.set_num_threads(1)
    torch.manual_seed(args.seed)
    np.random.seed(args.seed)

    args.output.mkdir(parents=True, exist_ok=True)
    base_cfg = load_config(args.config)
    if args.reuse_dir is not None:
        models, train_info = load_trained_models(args.reuse_dir, base_cfg)
    else:
        models, train_info = train_models(base_cfg, args.output, epochs=args.epochs, seed=args.seed)
    print('Training summary:', json.dumps(train_info), flush=True)

    controllers = ['PD', 'BPTT', 'SHAC', 'RTRRL_frozen', 'RTRRL_online']
    sample_periods = args.sample_periods
    delays = [0, 30, 45, 60]
    directions = ['CW', 'CCW']

    results = []
    for preset in PRESETS:
        for sample_ms in sample_periods:
            for delay_ms in delays:
                for direction in directions:
                    cfg = make_cfg(base_cfg, preset, sample_ms, delay_ms, direction, args.cycles)
                    cycle_steps = (360 // preset['phase_step_deg']) * round((sample_ms / 1000.0) / cfg['physics_timestep_s'])
                    for cname in controllers:
                        ctrl = make_controller(cname, models, delay_ms)
                        e = ReplicaExperiment(cfg, seed=args.seed, controller=ctrl)
                        unstable = False
                        try:
                            for _ in range(e.total_steps):
                                e.step()
                            stats = compute_teammate_stats(e.step_records, cycle_steps, sample_ms / 1000.0)
                        except RuntimeError:
                            unstable = True
                            stats = {
                                'rmse_x_deg': float('nan'), 'rmse_y_deg': float('nan'),
                                'rmse_x_95trim_deg': float('nan'), 'rmse_y_95trim_deg': float('nan'),
                                'rmse_x_ci95_deg': float('nan'), 'rmse_y_ci95_deg': float('nan'),
                                'max_err_x_deg': float('nan'), 'max_err_y_deg': float('nan'),
                                'delay_x_ms': float('nan'), 'delay_y_ms': float('nan'),
                                'delay_x_cmd_steps': float('nan'), 'delay_y_cmd_steps': float('nan'),
                                'torque_rms_Nm': [float('nan'), float('nan')],
                            }
                        row = {
                            'preset': preset['name'],
                            'sample_ms': sample_ms,
                            'delay_ms': delay_ms,
                            'direction': direction,
                            'controller': cname,
                            'unstable': unstable,
                            'contacts': e.contact_steps,
                            **stats,
                        }
                        results.append(row)

    csv_path = args.output / 'all_statistics.csv'
    fieldnames = list(results[0].keys())
    with csv_path.open('w', newline='') as f:
        w = csv.DictWriter(f, fieldnames=fieldnames)
        w.writeheader()
        w.writerows(results)
    (args.output / 'summary.json').write_text(json.dumps({'training': train_info, 'rows': results}, indent=2) + '\n')
    print(f'Saved {len(results)} experiment rows to {csv_path}', flush=True)


if __name__ == '__main__':
    main()
