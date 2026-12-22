"""Frozen, paired PD/RNN speed sweep in the unchanged native robot simulator."""
import argparse
import csv
import hashlib
import json
import os
from pathlib import Path
import numpy as np
import torch
from controllers.rnn import load_checkpoint, RNNController
from simulation.replica import ReplicaExperiment, load_config, validate_config, DEFAULT_CONFIG, FIELDS
from training.task import task_config
from scenarios.replica import relative_speed


class Metrics:
    def __init__(self, angle_scale):
        self.scale = np.asarray(angle_scale)
        self.n = self.contacts = self.near_limit = 0
        self.error2 = np.zeros(2)
        self.profile_error2 = np.zeros(2)
        self.shaping_error2 = np.zeros(2)
        self.max_error = np.zeros(2)
        self.effort2 = np.zeros(2)
        self.normalized_effort2 = np.zeros(2)

    def add(self, error, profile_error, shaping_error, torque, limits, contacts):
        self.n += 1
        self.error2 += error**2
        self.profile_error2 += profile_error**2
        self.shaping_error2 += shaping_error**2
        self.max_error = np.maximum(self.max_error, np.abs(error))
        self.effort2 += torque**2
        self.normalized_effort2 += (torque/limits)**2
        self.contacts += int(contacts > 0)
        self.near_limit += int(np.any(np.abs(torque/limits) >= .98))

    def finish(self):
        if not self.n:
            raise ValueError('Metric window has no samples')
        rms = np.sqrt(self.error2/self.n)
        return {'physics_steps': self.n, 'rms_error_deg': rms.tolist(),
                'max_error_deg': self.max_error.tolist(),
                'profile_rms_error_deg': np.sqrt(self.profile_error2/self.n).tolist(),
                'reference_shaping_rms_deg': np.sqrt(self.shaping_error2/self.n).tolist(),
                'normalized_mse': float(np.mean((rms/self.scale)**2)),
                'motor_torque_rms_Nm': np.sqrt(self.effort2/self.n).tolist(),
                'mean_normalized_effort': float(np.mean(self.normalized_effort2/self.n)),
                'near_limit_fraction': self.near_limit/self.n,
                'contact_steps': self.contacts}


def estimate_lag(rows, period, sample_period):
    """Positive lag means actual angle follows command; diagnostic only, not scoring."""
    result = []
    for i in range(2):
        target, actual = rows[:, i], rows[:, i+2]
        max_shift = min(int(min(period/4, 1.5)/sample_period), len(rows)//4)
        best = (-np.inf, 0)
        for lag in sorted(range(-max_shift, max_shift+1), key=abs):
            if lag > 0:
                a, b = target[:-lag], actual[lag:]
            elif lag < 0:
                a, b = target[-lag:], actual[:lag]
            else:
                a, b = target, actual
            a, b = a-a.mean(), b-b.mean()
            denominator = np.linalg.norm(a)*np.linalg.norm(b)
            correlation = float(np.dot(a, b)/denominator) if denominator > 1e-12 else -np.inf
            if correlation > best[0]+1e-12:
                best = (correlation, lag)
        result.append({'lag_ms': best[1]*sample_period*1000 if np.isfinite(best[0]) else None,
                       'correlation': best[0] if np.isfinite(best[0]) else None})
    return result


def evaluate_case(config, kind, model, checkpoint, checkpoint_path, seed, prefix):
    policy = None if kind == 'pd' else RNNController(model, checkpoint_path, checkpoint['training'])
    e = ReplicaExperiment(config, seed, controller=policy)
    e.run_label = f'Controlled speed sweep | {kind.upper()}'
    scale = np.array([max(abs(v) for v in config['trajectory'][k])
                      for k in ['base_range_deg', 'arm_range_deg']])
    full, steady = Metrics(scale), Metrics(scale)
    phase_step = config['trajectory']['phase_step_deg']
    cycle_steps = (360//phase_step)*e.command_steps
    period = cycle_steps*e.m.opt.timestep
    fingerprint = hashlib.sha256()
    initial_state = np.r_[e.d.qpos, e.d.qvel].tolist()
    for _ in range(e.total_steps):
        e.step()
        fingerprint.update(np.r_[e.command_deg, e.reference].astype('<f8').tobytes())
        actual = np.rad2deg((e.d.qpos[e.qadr]-e.home)*e.signed_gears/e.gears)
        reference = np.rad2deg(e.reference/e.gears)
        error, profile_error = actual-e.command_deg, actual-reference
        shaping_error = reference-e.command_deg
        args = (error, profile_error, shaping_error, e.d.ctrl, e.limit, e.d.ncon)
        full.add(*args)
        if e.count > cycle_steps:
            steady.add(*args)
        if np.any(np.abs(e.d.ctrl) > e.limit+1e-12):
            raise RuntimeError('Controller exceeded common torque limits')
    with prefix.with_suffix('.csv').open('w', newline='') as stream:
        writer = csv.writer(stream);writer.writerow(FIELDS);writer.writerows(e.records)
    prefix.with_suffix('.metadata.json').write_text(json.dumps(e.metadata(), indent=2)+'\n')
    rows = np.asarray(e.records)
    lag = estimate_lag(rows[rows[:, 8] >= period-1e-9],period,config['trajectory']['sample_period_s'])
    return {'controller': kind, 'phase_step_deg': phase_step,
            'speed_multiplier': round(relative_speed(config['trajectory']),12),
            'direction': config['trajectory']['direction'], 'cycles': config['trajectory']['cycles'],
            'period_s': period, 'initial_state': initial_state,
            'reference_fingerprint': fingerprint.hexdigest(),
            'model_sha256': hashlib.sha256(e.model_xml.encode()).hexdigest(),
            'full': full.finish(), 'steady': steady.finish(),
            'steady_lag': lag, 'csv_file': str(prefix.name+'.csv')}


def pool(cases, scope):
    metrics = [case[scope] for case in cases]
    n = np.array([m['physics_steps'] for m in metrics],dtype=float)
    weights = n/n.sum()
    result = {'physics_steps': int(n.sum())}
    for key in ['rms_error_deg','profile_rms_error_deg','reference_shaping_rms_deg','motor_torque_rms_Nm']:
        values = np.array([m[key] for m in metrics])
        result[key] = np.sqrt(np.sum(weights[:,None]*values**2,axis=0)).tolist()
    result['max_error_deg'] = np.max([m['max_error_deg'] for m in metrics],axis=0).tolist()
    for key in ['normalized_mse','mean_normalized_effort','near_limit_fraction']:
        result[key] = float(np.dot(weights,[m[key] for m in metrics]))
    result['contact_steps'] = sum(m['contact_steps'] for m in metrics)
    return result


def plots(output, cases, aggregates, training_speed, cycles):
    os.environ.setdefault('MPLCONFIGDIR', str(output/'.matplotlib'))
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    plt.rcParams.update({'font.size':10,'axes.spines.top':False,'axes.spines.right':False,
                         'figure.facecolor':'white','savefig.facecolor':'white'})
    created=[]
    colors={'pd':'#2369a2','rnn':'#d66b20'}
    speeds=sorted(set(a['speed_multiplier'] for a in aggregates))
    def values(kind):
        return sorted([a for a in aggregates if a['controller']==kind and a['scope']=='steady'],key=lambda a:a['speed_multiplier'])
    fig,axes=plt.subplots(1,2,figsize=(11,4.5),layout='constrained')
    for i,label in enumerate(['Base','Arm']):
        for kind in ['pd','rnn']:
            axes[i].plot(speeds,[a['rms_error_deg'][i] for a in values(kind)],'o-',label=kind.upper(),color=colors[kind],lw=2)
        axes[i].axvline(training_speed,color='#999',ls=':',label='RNN training speed')
        axes[i].set(title=f'{label} tracking',xlabel='Target speed relative to 5.4 s per loop',ylabel='RMS angular error (deg)',xticks=speeds)
        axes[i].set_xticklabels([f'{s:g}x' for s in speeds]);axes[i].set_ylim(bottom=0);axes[i].grid(alpha=.2);axes[i].legend()
    fig.suptitle(f'PD vs frozen RNN | cycles 2-{cycles}, pooled CW + CCW\nSame robot, inputs, timing, initial pose and motor limits',fontsize=12)
    for extension in ['png','svg']:fig.savefig(output/('tracking_by_speed.'+extension),dpi=180)
    created.append(fig)
    fig,axes=plt.subplots(1,2,figsize=(11,4.5),layout='constrained')
    for kind in ['pd','rnn']:
        data=values(kind)
        axes[0].plot(speeds,[100*np.sqrt(a['mean_normalized_effort']) for a in data],'o-',label=kind.upper(),color=colors[kind],lw=2)
        axes[1].plot(speeds,[100*a['near_limit_fraction'] for a in data],'o-',label=kind.upper(),color=colors[kind],lw=2)
    for ax in axes:
        ax.set_xlabel('Target speed relative to 5.4 s per loop');ax.set_xticks(speeds,[f'{s:g}x' for s in speeds]);ax.grid(alpha=.2);ax.legend()
    axes[0].set(title='Motor effort',ylabel='RMS normalized motor torque (%)')
    axes[1].set(title='Near actuator limit',ylabel='Steps with a motor at >=98% of limit (%)')
    axes[0].set_ylim(bottom=0)
    maximum_near=max(100*a['near_limit_fraction'] for a in aggregates if a['scope']=='steady')
    axes[1].set_ylim(0,max(1.,maximum_near*1.1))
    fig.suptitle('Effort and limits | same steady-cycle scoring window',fontsize=12)
    for extension in ['png','svg']:fig.savefig(output/('effort_by_speed.'+extension),dpi=180)
    created.append(fig)
    fig,axes=plt.subplots(1,2,figsize=(11,4.5),layout='constrained')
    for i,label in enumerate(['Base','Arm']):
        for kind in ['pd','rnn']:
            axes[i].plot(speeds,[a['profile_rms_error_deg'][i] for a in values(kind)],'o-',
                         label=kind.upper()+' vs shaped reference',color=colors[kind],lw=2)
        axes[i].plot(speeds,[a['reference_shaping_rms_deg'][i] for a in values('pd')],'s--',
                     color='#777',label='Shared shaping gap vs command',lw=1.5)
        axes[i].set(title=label,xlabel='Target speed',ylabel='RMS angular difference (deg)',xticks=speeds)
        axes[i].set_xticklabels([f'{v:g}x' for v in speeds]);axes[i].set_ylim(bottom=0)
        axes[i].grid(alpha=.2);axes[i].legend(fontsize=8)
    fig.suptitle('Diagnostic: controller tracking versus shared reference shaping',fontsize=12)
    for extension in ['png','svg']:fig.savefig(output/('reference_diagnostics.'+extension),dpi=180)
    created.append(fig)
    # A representative overlay at the training speed, including shaded startup.
    selected=[c for c in cases if np.isclose(c['speed_multiplier'],training_speed) and c['direction']=='CW']
    if selected:
        fig,axes=plt.subplots(2,1,figsize=(11,6),sharex=True,layout='constrained')
        for kind in ['pd','rnn']:
            case=next(c for c in selected if c['controller']==kind)
            rows=np.genfromtxt(output/'raw'/case['csv_file'],delimiter=',',skip_header=1)
            for i,ax in enumerate(axes):
                if kind=='pd':ax.plot(rows[:,8],rows[:,i],color='#444',ls='--',label='Command',lw=1.5)
                ax.plot(rows[:,8],rows[:,i+2],label=kind.upper(),color=colors[kind],lw=1.5)
                if kind=='pd':ax.axvspan(0,case['period_s'],color='#ddd',alpha=.45,label='Startup: excluded from steady score')
                ax.set_ylabel(['Base angle (deg)','Arm angle (deg)'][i]);ax.grid(alpha=.2)
        axes[0].legend(ncol=2);axes[1].set_xlabel('Simulation time (s)')
        fig.suptitle(f'Time-aligned angular tracking | {training_speed:g}x speed, CW',fontsize=12)
        for extension in ['png','svg']:fig.savefig(output/('trace_overlay_training_speed.'+extension),dpi=180)
        created.append(fig)

    for figure in created:
        plt.close(figure)


def report(output,manifest,cases,aggregates):
    speeds=sorted(set(a['speed_multiplier'] for a in aggregates))
    interval_ms = manifest['config']['trajectory']['sample_period_s'] * 1000
    delays = manifest['config'].get('delays', {})
    pos_ms = delays.get('obs_delay_ms', 0)
    vel_ms = 0 if delays.get('local_velocity') else pos_ms
    lines=['# Controlled PD versus RNN speed comparison','',
           'Frozen controllers on the current uncalibrated replica. No retraining or gain tuning was performed.', '',
           '## Protocol','',
           f'- {len(cases)} individual runs ({len(cases)//2} matched PD/RNN pairs): {len(speeds)} speeds and both CW/CCW directions.',
           f'- {manifest["cycles"]} cycles per run; score all steps and separately exclude the first cycle.',
           '- Reset to identical nominal home and zero velocity for each run; reset RNN hidden state only at run start.',
           f'- Both controllers use a {pos_ms:g} ms position delay and a {vel_ms:g} ms velocity delay.',
           '- Same raw commands, profiled references, configured controller/physics timing, command timing and motor limits.',
           '- Pair checks verify identical initial states, model XML and all-step reference fingerprints.',
           '- RNN checkpoint stays fixed. Current PD gains stay fixed. Deterministic feedback: repeated identical seeds would not provide independent trials.',
           '- Primary error is time-aligned raw angular error; no phase alignment or best-fit shape correction.', '',
           '## Steady-cycle results','',
           'RMS values pool squared errors over both directions and all steady physics steps. Lower is better.', '',
           '| Speed | Period (s) | PD base RMS (deg) | RNN base RMS (deg) | PD arm RMS (deg) | RNN arm RMS (deg) | RNN normalized MSE change |',
           '| --- | ---: | ---: | ---: | ---: | ---: | ---: |']
    for speed in speeds:
        data={a['controller']:a for a in aggregates if a['scope']=='steady' and a['speed_multiplier']==speed}
        pd,rnn=data['pd'],data['rnn'];change=100*(rnn['normalized_mse']/pd['normalized_mse']-1)
        lines.append(f'| {speed:g}x | {pd["period_s"]:.3f} | {pd["rms_error_deg"][0]:.2f} | {rnn["rms_error_deg"][0]:.2f} | {pd["rms_error_deg"][1]:.2f} | {rnn["rms_error_deg"][1]:.2f} | {change:+.1f}% |')
    contacts=sum(c['full']['contact_steps'] for c in cases)
    lines += ['', 'Normalized MSE gives equal weight to errors normalized by the configured base/arm mapping bounds (60/20 degrees). Negative change favors RNN; inspect each axis separately.',
              '',f'Total contact steps across all runs: **{contacts}**. RNN training speed was **{manifest["rnn_training_speed_multiplier"]:g}x**.', '',
              '## Interpretation and limitations','',
              '- This compares the existing PD gains with one saved RNN seed/checkpoint, not the best achievable PD and RNN controllers.',
              f'- Speed {manifest["rnn_training_speed_multiplier"]:g}x was used in the original RNN training. Other speeds were not used for its gradient updates; this sweep does not select or update the model.',
              '- Faster targets can exceed the shared reference shaper\'s speed/acceleration limits. Results include this common shaping delay; profile-tracking and shaping errors are recorded separately. Inspect reference_diagnostics.png before attributing high raw-command errors solely to either controller.',
              f'- Steady scores include the final {interval_ms:g} ms endpoint hold. Full-run scores include startup.',
              f'- Diagnostic correlation lags use {interval_ms:g} ms samples. Error metrics use the original time alignment.',
              '- The robot configuration remains unvalidated against hardware. These are controlled simulation results, without statistical confidence claims from repeated deterministic runs.', '',
              '## Files','',
              '- `tracking_by_speed.png` / `.svg`: per-axis steady RMS versus speed.',
              '- `effort_by_speed.png` / `.svg`: normalized motor effort and near-limit fractions.',
              '- `reference_diagnostics.png` / `.svg`: controller-versus-reference error and the shared shaping gap (these RMS quantities are not additive).',
              '- `trace_overlay_training_speed.png` / `.svg`: command, PD and RNN trajectories at training speed.',
              '- `summary.csv`: full/steady direction-pooled metrics.',
              '- `cases.json`: individual direction results, lag diagnostics and pairing fingerprints.',
              '- `protocol.json`: frozen configuration, versions and checkpoint hashes.',
              '- `raw/`: command-sampled CSVs and simulator metadata for every run.']
    (output/'report.md').write_text('\n'.join(lines)+'\n')


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--config',type=Path,default=DEFAULT_CONFIG)
    parser.add_argument('--checkpoint',type=Path,required=True)
    parser.add_argument('--phase-steps',type=int,nargs='+',default=[1,2,3,4,6,8])
    parser.add_argument('--feedback-delay-ms', type=float, help='Delay position and velocity for both controllers')
    parser.add_argument('--cycles',type=int,default=3)
    parser.add_argument('--seed',type=int,default=7)
    parser.add_argument('--output',type=Path,default=Path('results/runs/controller_speed_sweep'))
    args=parser.parse_args()
    if args.cycles<2 or any(s<1 or s>360 or 360%s for s in args.phase_steps):
        parser.error('Use at least two cycles and phase steps that divide 360')
    if args.output.exists() and any(args.output.iterdir()):
        parser.error('Choose a new/empty output directory to preserve existing results')
    config=load_config(args.config)
    if args.feedback_delay_ms is not None:
        config.setdefault('delays', {}).update(obs_delay_ms=args.feedback_delay_ms, local_velocity=False)
        try:
            validate_config(config)
        except ValueError as error:
            parser.error(str(error))
    if any(a['encoder_noise_std_motor_deg'] or a['encoder_step_motor_deg'] for a in config['axes']):
        parser.error('This controlled deterministic sweep requires zero encoder noise/quantization')
    import importlib.util
    if importlib.util.find_spec('matplotlib') is None:
        parser.error('Install requirements-training.txt before running the comparison')
    torch.set_num_threads(1)
    model,checkpoint=load_checkpoint(args.checkpoint,config)
    checkpoint_hash=hashlib.sha256(args.checkpoint.read_bytes()).hexdigest()
    before_weights={k:v.clone() for k,v in model.state_dict().items()}
    training_cfg=checkpoint['config']['trajectory']
    training_speed=round(relative_speed(training_cfg),12)
    args.output.mkdir(parents=True,exist_ok=True);(args.output/'raw').mkdir()
    import mujoco
    manifest={'status':'running','config':config,'seed':args.seed,'cycles':args.cycles,
              'phase_steps':sorted(set(args.phase_steps)), 'directions':['CW','CCW'],
              'checkpoint_sha256':checkpoint_hash,'selected_epoch':checkpoint['training'].get('selected_epoch'),
              'rnn_training_speed_multiplier':training_speed,'torch_version':str(torch.__version__),
              'mujoco_version':mujoco.__version__,'numpy_version':np.__version__,
              'scoring':'every physics step, raw command error; steady excludes first cycle',
              'hardware_validated':False,'retraining':False}
    (args.output/'protocol.json').write_text(json.dumps(manifest,indent=2)+'\n')
    cases=[]
    for phase_step in sorted(set(args.phase_steps)):
        for direction in ['CW','CCW']:
            cfg=task_config(config,phase_step=phase_step,direction=direction,cycles=args.cycles)
            pair=[]
            for kind in ['pd','rnn']:
                prefix=args.output/'raw'/f'step{phase_step:02}_{direction.lower()}_{kind}'
                result=evaluate_case(cfg,kind,model,checkpoint,args.checkpoint,args.seed,prefix)
                cases.append(result);pair.append(result)
                rms=result['steady']['rms_error_deg']
                print(f'{result["speed_multiplier"]:4.2f}x {direction:3} {kind.upper():3}: steady RMS base={rms[0]:6.2f} arm={rms[1]:6.2f} deg; contacts={result["full"]["contact_steps"]}',flush=True)
            for key in ['initial_state','reference_fingerprint','model_sha256']:
                if pair[0][key]!=pair[1][key]:raise RuntimeError(f'Uncontrolled pair: {key}')
            (args.output/'cases.json').write_text(json.dumps(cases,indent=2)+'\n')
    if hashlib.sha256(args.checkpoint.read_bytes()).hexdigest()!=checkpoint_hash:
        raise RuntimeError('Checkpoint file changed during evaluation')
    for key,value in model.state_dict().items():
        if not torch.equal(value,before_weights[key]):raise RuntimeError('Model weights changed during evaluation')
    aggregates=[]
    for speed in sorted(set(c['speed_multiplier'] for c in cases)):
        for kind in ['pd','rnn']:
            group=[c for c in cases if c['speed_multiplier']==speed and c['controller']==kind]
            for scope in ['full','steady']:
                aggregates.append({'speed_multiplier':speed,'period_s':group[0]['period_s'],
                                   'controller':kind,'scope':scope,**pool(group,scope)})
    (args.output/'summary.json').write_text(json.dumps(aggregates,indent=2)+'\n')
    with (args.output/'summary.csv').open('w',newline='') as stream:
        columns=['speed_multiplier','period_s','controller','scope','base_rms_deg','arm_rms_deg',
                 'base_max_deg','arm_max_deg','normalized_mse','mean_normalized_effort','near_limit_fraction','contact_steps','physics_steps']
        writer=csv.DictWriter(stream,fieldnames=columns);writer.writeheader()
        for a in aggregates:
            row={k:a[k] for k in columns if k in a}
            row.update(base_rms_deg=a['rms_error_deg'][0],arm_rms_deg=a['rms_error_deg'][1],
                       base_max_deg=a['max_error_deg'][0],arm_max_deg=a['max_error_deg'][1]);writer.writerow(row)
    plots(args.output,cases,aggregates,training_speed,args.cycles)
    report(args.output,manifest,cases,aggregates)
    manifest['status']='complete';manifest['paired_conditions_verified']=True;manifest['weights_unchanged']=True
    (args.output/'protocol.json').write_text(json.dumps(manifest,indent=2)+'\n')
    print(f'Saved controlled comparison to {args.output}',flush=True)


if __name__=='__main__':main()
