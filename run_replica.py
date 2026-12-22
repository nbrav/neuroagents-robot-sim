"""Run or describe the provisional hardware-replica notebook experiment."""
import argparse
import csv
from copy import deepcopy
import json
from pathlib import Path
from scenarios.presets import apply_preset, set_timing
from simulation.replica import ReplicaExperiment, load_config, DEFAULT_CONFIG, FIELDS


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--config', type=Path, default=DEFAULT_CONFIG)
    parser.add_argument('--preset', help='Tracking preset: 60_20_step4, 40_15_step2, 30_10_step2')
    parser.add_argument('--sample-period-ms', type=float, help='Command/log interval, not physics/PD timestep')
    parser.add_argument('--speed-basis', choices=['motor','joint'], help='Choose motor-shaft or joint speed units')
    parser.add_argument('--headless', action='store_true')
    parser.add_argument('--describe', action='store_true', help='Print all assumptions without starting physics')
    parser.add_argument('--direction', choices=['CW', 'CCW'])
    parser.add_argument('--cycles', type=int)
    parser.add_argument('--feedback-delay-ms', type=float, help='Age of the encoder position and velocity used for control, in ms')
    parser.add_argument('--local-velocity', action='store_true',
                        help='Use current motor velocity while position feedback stays delayed')
    speed = parser.add_mutually_exclusive_group()
    speed.add_argument('--loop-period-ms', type=float, help='Set loop duration via an integer phase step')
    speed.add_argument('--phase-step-deg', type=int, help='Phase advance per command; 2 is half the default target speed of 4')
    parser.add_argument('--seed', type=int, default=7)
    parser.add_argument('--controller', choices=['pd', 'rnn', 'shac', 'rtrrl'], default='pd')
    parser.add_argument('--run-label', help='Optional short name displayed in the viewer and saved in metadata')
    parser.add_argument('--no-hud', action='store_true', help='Hide the on-screen run information')
    parser.add_argument('--checkpoint', type=Path, help='Trained checkpoint when --controller is rnn, shac, or rtrrl')
    parser.add_argument('--csv', type=Path)
    parser.add_argument('--plot', type=Path, help='Angular tracking and actual tool-projection SVG')
    args = parser.parse_args()
    try:
        config = deepcopy(load_config(args.config))
        if args.preset is not None or args.sample_period_ms is not None or args.speed_basis is not None:
            config = apply_preset(config, args.preset, args.sample_period_ms, args.speed_basis)
        if args.direction:
            config['trajectory']['direction'] = args.direction
        if args.cycles is not None:
            config['trajectory']['cycles'] = args.cycles
        if args.phase_step_deg is not None:
            config['trajectory']['phase_step_deg'] = args.phase_step_deg
        set_timing(config, args.feedback_delay_ms, args.loop_period_ms)
        if args.local_velocity:
            config.setdefault('delays', {})['local_velocity'] = True
        if args.describe:
            from simulation.replica import validate_config
            validate_config(config)
            print(json.dumps(config, indent=2))
            return
        controller = None
        if args.controller in ('rnn', 'shac', 'rtrrl'):
            if args.checkpoint is None:
                parser.error(f'--controller {args.controller} requires --checkpoint')
            try:
                if args.controller == 'rnn':
                    from controllers.rnn import load_checkpoint, RNNController
                    model, checkpoint = load_checkpoint(args.checkpoint, config)
                    controller = RNNController(model, args.checkpoint, checkpoint.get('training'))
                elif args.controller == 'shac':
                    from controllers.shac import load_shac_checkpoint, SHACController
                    model, checkpoint = load_shac_checkpoint(args.checkpoint, config)
                    controller = SHACController(model, args.checkpoint, checkpoint.get('training'))
                else:
                    from controllers.rtrrl import load_rtrrl_checkpoint, RTRRLController
                    model, checkpoint = load_rtrrl_checkpoint(args.checkpoint, config)
                    controller = RTRRLController(model, args.checkpoint, checkpoint.get('training'))
            except ImportError:
                parser.error('Install requirements-training.txt to run neural controllers')
        elif args.checkpoint is not None:
            parser.error('--checkpoint is only used with neural controllers')
        e = ReplicaExperiment(config, args.seed, controller=controller)
        e.run_label = args.run_label
    except (ValueError, KeyError, TypeError) as error:
        parser.error(str(error))
    print('PROVISIONAL simulation: drive mapping, PD gains and physical parameters are NOT confirmed by the hardware team.', flush=True)
    print('Controlled joints: '+', '.join(a['joint'] for a in config['axes']), flush=True)
    dt_ms = e.m.opt.timestep * 1000
    print(f'Command interval {e.trajectory.period*1000:g} ms, position delay '
          f'{e.obs_delay_steps*dt_ms:g} ms, velocity delay {e.velocity_delay_steps*dt_ms:g} ms, phase step '
          f'{config["trajectory"]["phase_step_deg"]} deg', flush=True)
    try:
        if args.headless:
            for _ in range(e.total_steps):
                e.step()
        else:
            from simulation.viewer import run_viewer
            run_viewer(e, show_hud=not args.no_hud)
    finally:
        if e.records:
            print(e.summary())
            if args.plot:
                e.save_plot(args.plot)
        if args.csv:
            args.csv.parent.mkdir(parents=True, exist_ok=True)
            with args.csv.open('w', newline='') as f:
                writer = csv.writer(f)
                writer.writerow(FIELDS)
                writer.writerows(e.records)
            from simulation.tracking_statistics import tracking_statistics
            args.csv.with_suffix('.statistics.json').write_text(json.dumps(
                (tracking_statistics([e.records], config['trajectory']['sample_period_s'])
                 if e.records else {'status': 'no_samples'}), indent=2)+'\n')
            args.csv.with_suffix('.metadata.json').write_text(json.dumps(e.metadata(), indent=2)+'\n')
            # Include the exact generated plant for reproducibility.
            args.csv.with_suffix('.model.xml').write_text(e.model_xml+'\n')
            print(f'Saved {args.csv} with metadata and generated model')


if __name__ == '__main__':
    main()
