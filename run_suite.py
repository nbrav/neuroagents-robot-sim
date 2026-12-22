"""Compare PD tracking across presets, command intervals, directions and feedback delays."""
import argparse
import csv
import json
from itertools import product
from pathlib import Path
import numpy as np
from scenarios.presets import apply_preset, set_timing
from simulation.replica import ReplicaExperiment, load_config, validate_config, DEFAULT_CONFIG, FIELDS
from simulation.tracking_statistics import tracking_statistics


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--config', type=Path, default=DEFAULT_CONFIG)
    parser.add_argument('--output', type=Path, required=True, help='New or empty directory')
    parser.add_argument('--cycles', type=int, help='Override inherited five-cycle trial length')
    parser.add_argument('--repeats', type=int, default=1)
    parser.add_argument('--seed', type=int, default=7)
    parser.add_argument('--speed-basis', choices=['motor', 'joint'])
    parser.add_argument('--preset', help='Restrict the sweep to one tracking preset')
    parser.add_argument('--direction', choices=['CW', 'CCW'], help='Restrict the sweep to one direction')
    parser.add_argument('--sample-periods-ms', nargs='+', type=int, help='Command/log intervals in ms')
    parser.add_argument('--feedback-delays-ms', nargs='+', type=int, help='Encoder feedback delays in ms')
    parser.add_argument('--loop-period-ms', type=float, help='Keep loop duration fixed by adjusting phase steps')
    args = parser.parse_args()
    if args.repeats <= 0 or args.cycles is not None and args.cycles <= 0:
        parser.error('Repeats and cycles must be positive')
    if args.output.exists() and any(args.output.iterdir()):
        parser.error('Use a new or empty output directory')
    base = load_config(args.config)
    protocol = base.get('protocol')
    if protocol is None:
        parser.error('Configuration has no test matrix')
    presets = [args.preset] if args.preset else [p['id'] for p in protocol['presets']]
    periods = args.sample_periods_ms or protocol['sample_period_ms']
    directions = [args.direction] if args.direction else protocol['directions']
    delays = args.feedback_delays_ms or [base.get('delays', {}).get('obs_delay_ms', 0)]
    if len(set(periods)) != len(periods) or len(set(delays)) != len(delays):
        parser.error('Command intervals and feedback delays must each be unique')
    # Validate the complete sweep before creating any output.
    cases = []
    for preset, period, direction, delay in product(presets, periods, directions, delays):
        try:
            cfg = apply_preset(base, preset, period, args.speed_basis)
            cfg['trajectory']['direction'] = direction
            if args.cycles is not None:
                cfg['trajectory']['cycles'] = args.cycles
            set_timing(cfg, delay, args.loop_period_ms)
            validate_config(cfg)
        except ValueError as error:
            parser.error(str(error))
        cases.append((preset, period, direction, delay, cfg))
    args.output.mkdir(parents=True, exist_ok=True)
    (args.output/'protocol.json').write_text(json.dumps({
        'hardware_validated': False, 'config': base, 'repeats': args.repeats,
        'cycles_override': args.cycles, 'seed': args.seed,
        'speed_basis_override': args.speed_basis, 'presets': presets, 'directions': directions,
        'sample_periods_ms': periods, 'feedback_delays_ms': delays, 'loop_period_ms': args.loop_period_ms,
        'note': 'Synthetic series; repeated identical deterministic runs do not constitute independent statistical evidence.'}, indent=2)+'\n')
    timing_sweep = (args.feedback_delays_ms is not None or args.loop_period_ms is not None
                    or args.sample_periods_ms is not None or any(delays))
    summary = []
    for preset, period, direction, delay, cfg in cases:
        name = f'{preset}_{period}ms_{direction}'
        if args.feedback_delays_ms is not None or delay:
            name += f'_delay{delay}ms'
        case = args.output / name
        case.mkdir()
        trials = []
        squared_error = np.zeros(2)
        total_steps = limited_steps = 0
        for trial_id in range(args.repeats):
            e = ReplicaExperiment(cfg, args.seed+trial_id)
            # Exclude the extra terminal hold when comparing equal-duration loops.
            end = e.total_steps - e.command_steps if args.loop_period_ms is not None else e.total_steps
            for _ in range(end):
                e.step()
            if timing_sweep:
                steps = np.asarray(e.step_records)
                squared_error += np.sum((steps[:, 2:4] - steps[:, :2])**2, axis=0)
                total_steps += e.count
                limited_steps += e.saturated_steps
                del steps
            # Preserve the final command sample in the normal protocol logs.
            for _ in range(end, e.total_steps):
                e.step()
            rows = np.asarray(e.records)
            trials.append(rows)
            with (case/f'trial_{trial_id+1}.csv').open('w', newline='') as f:
                w = csv.writer(f)
                w.writerow([*FIELDS, 'series_id'])
                w.writerows([*row, trial_id+1] for row in e.records)
            (case/f'trial_{trial_id+1}.metadata.json').write_text(json.dumps(e.metadata(),indent=2)+'\n')
            if trial_id == 0:
                (case/'model.xml').write_text(e.model_xml+'\n')
        metrics = tracking_statistics(trials, cfg['trajectory']['sample_period_s'])
        (case/'statistics.json').write_text(json.dumps(metrics, indent=2)+'\n')
        row = {'preset':preset, 'period_ms':period, 'direction':direction,
               'speed_basis':cfg['protocol']['speed_basis'], 'repeats':args.repeats}
        for axis in ['x','y']:
            for key in ['rmse_deg','rmse_lowest_error_95pct_deg','max_abs_error_deg',
                        'mean_lag_steps','rounded_mean_lag_steps','mean_lag_ms','rounded_mean_lag_ms']:
                row[f'{axis}_{key}'] = metrics[axis][key]
        if timing_sweep:
            rms = np.sqrt(squared_error / total_steps)
            row.update(feedback_delay_ms=delay, phase_step_deg=cfg['trajectory']['phase_step_deg'],
                       x_physics_rmse_deg=float(rms[0]), y_physics_rmse_deg=float(rms[1]),
                       physics_samples=total_steps, torque_limited_pct=100 * limited_steps / total_steps)
        summary.append(row)
        with (args.output/'summary.csv').open('w', newline='') as f:
            w = csv.DictWriter(f, fieldnames=list(summary[0]))
            w.writeheader()
            w.writerows(summary)
        if timing_sweep:
            score = (f"physics RMSE X={rms[0]:.2f}, Y={rms[1]:.2f} deg, "
                     f"torque limited {row['torque_limited_pct']:.1f}%")
        else:
            score = f"command-sampled RMSE X={row['x_rmse_deg']:.2f}, Y={row['y_rmse_deg']:.2f} deg"
        print(f"{len(summary):2}/{len(cases)} {case.name}: {score}", flush=True)
    (args.output/'summary.json').write_text(json.dumps(summary, indent=2)+'\n')
    print(f'Saved all {len(summary)} conditions to {args.output}')


if __name__ == '__main__':
    main()
