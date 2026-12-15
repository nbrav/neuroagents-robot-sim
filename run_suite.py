"""Run 3 tracking presets x 3 intervals x 2 directions, with unchanged PD gains."""
import argparse
import csv
import json
from pathlib import Path
import numpy as np
from scenarios.presets import apply_preset
from simulation.replica import ReplicaExperiment, load_config, DEFAULT_CONFIG, FIELDS
from simulation.tracking_statistics import tracking_statistics


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--config', type=Path, default=DEFAULT_CONFIG)
    parser.add_argument('--output', type=Path, required=True, help='New or empty directory')
    parser.add_argument('--cycles', type=int, help='Override inherited five-cycle trial length')
    parser.add_argument('--repeats', type=int, default=1)
    parser.add_argument('--seed', type=int, default=7)
    parser.add_argument('--speed-basis', choices=['motor', 'joint'])
    args = parser.parse_args()
    if args.repeats <= 0 or args.cycles is not None and args.cycles <= 0:
        parser.error('Repeats and cycles must be positive')
    if args.output.exists() and any(args.output.iterdir()):
        parser.error('Use a new or empty output directory')
    base = load_config(args.config)
    protocol = base.get('protocol')
    if protocol is None:
        parser.error('Configuration has no test matrix')
    args.output.mkdir(parents=True, exist_ok=True)
    (args.output/'protocol.json').write_text(json.dumps({
        'hardware_validated': False, 'config': base, 'repeats': args.repeats,
        'cycles_override': args.cycles, 'seed': args.seed,
        'speed_basis_override': args.speed_basis,
        'note': 'Synthetic series; repeated identical deterministic runs do not constitute independent statistical evidence.'}, indent=2)+'\n')
    summary = []
    for preset in protocol['presets']:
        for period in protocol['sample_period_ms']:
            for direction in protocol['directions']:
                cfg = apply_preset(base, preset['id'], period, args.speed_basis)
                cfg['trajectory']['direction'] = direction
                if args.cycles is not None:
                    cfg['trajectory']['cycles'] = args.cycles
                case = args.output/f"{preset['id']}_{period}ms_{direction}"
                case.mkdir()
                trials = []
                for trial_id in range(args.repeats):
                    e = ReplicaExperiment(cfg, args.seed+trial_id)
                    for _ in range(e.total_steps):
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
                row = {'preset':preset['id'], 'period_ms':period, 'direction':direction,
                       'speed_basis':cfg['protocol']['speed_basis'], 'repeats':args.repeats}
                for axis in ['x','y']:
                    for key in ['rmse_deg','rmse_lowest_error_95pct_deg','max_abs_error_deg',
                                'mean_lag_steps','rounded_mean_lag_steps','mean_lag_ms','rounded_mean_lag_ms']:
                        row[f'{axis}_{key}'] = metrics[axis][key]
                summary.append(row)
                with (args.output/'summary.csv').open('w', newline='') as f:
                    w = csv.DictWriter(f, fieldnames=list(summary[0]))
                    w.writeheader()
                    w.writerows(summary)
                print(f"{len(summary):2}/18 {case.name}: RMSE X={metrics['x']['rmse_deg']:.2f}, Y={metrics['y']['rmse_deg']:.2f} deg", flush=True)
    (args.output/'summary.json').write_text(json.dumps(summary, indent=2)+'\n')
    print(f'Saved all {len(summary)} conditions to {args.output}')


if __name__ == '__main__':
    main()
