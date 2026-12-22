"""Train and evaluate a standalone RNN on the frozen replica using native-MuJoCo BPTT."""
import argparse
import hashlib
import json
from pathlib import Path
import time
import numpy as np
import torch
from controllers.rnn import MotorRNN, save_checkpoint, load_checkpoint
from simulation.replica import load_config, validate_config, DEFAULT_CONFIG
from training.task import task_config, evaluate
from training.bptt import imitate_pd, train_epoch, validation_score


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--config', type=Path, default=DEFAULT_CONFIG)
    parser.add_argument('--output', type=Path, default=Path('results/runs/rnn_bptt'))
    parser.add_argument('--epochs', type=int, default=12)
    parser.add_argument('--warmup-steps', type=int, default=150)
    parser.add_argument('--hidden-size', type=int, default=32)
    parser.add_argument('--phase-step-deg', type=int, default=2)
    parser.add_argument('--feedback-delay-ms', type=float,
                        help='Delay encoder position and velocity in training and evaluation')
    parser.add_argument('--chunk-ms', type=float, default=500.)
    parser.add_argument('--learning-rate', type=float, default=.001)
    parser.add_argument('--seed', type=int, default=7)
    args = parser.parse_args()
    if args.epochs < 1 or args.warmup_steps < 0 or args.hidden_size < 1 or args.chunk_ms <= 0 or args.learning_rate <= 0:
        parser.error('Invalid training settings')
    torch.set_num_threads(1)
    torch.manual_seed(args.seed)
    np.random.seed(args.seed)
    config = task_config(load_config(args.config), phase_step=args.phase_step_deg)
    delays = config.setdefault('delays', {})
    if args.feedback_delay_ms is not None:
        delays.update(obs_delay_ms=args.feedback_delay_ms, local_velocity=False)
    if delays.get('act_delay_ms', 0):
        parser.error('BPTT supports feedback delay only')
    try:
        validate_config(config)
    except ValueError as error:
        parser.error(str(error))
    from training.dynamics import NativePlant
    NativePlant(config)  # Fail before creating output if unsupported sensor settings/model.
    chunk_steps = max(1, round(args.chunk_ms/(1000*config['physics_timestep_s'])))
    if args.output.exists() and any(args.output.iterdir()):
        parser.error('Output directory is not empty; choose a new --output to preserve earlier trials')
    args.output.mkdir(parents=True, exist_ok=True)
    model = MotorRNN.from_config(config, args.hidden_size)
    settings = {'algorithm':'truncated BPTT with native centered MuJoCo Jacobians',
                'feedback_delay_ms':delays.get('obs_delay_ms', 0),
                'seed':args.seed, 'epochs':args.epochs, 'hidden_units':args.hidden_size,
                'chunk_steps':chunk_steps,'learning_rate':args.learning_rate,
                'warmup_steps':args.warmup_steps,'warmup':'PD torque imitation initialization',
                'effort_weight':1e-4,'torque_change_weight':1e-4,
                'phase_input':False,'controller_period_s':config['physics_timestep_s'],
                'checkpoint_selection':'minimum validation normalized angle MSE; initial posture offset [2,-1] deg',
                'training_tasks':'CW and CCW, one cycle each at chosen phase step, nominal home',
                'test_tasks':'untouched nominal-home trials at training speed and held-out speeds',
                'hardware_validated':False, 'torch_version':str(torch.__version__)}
    (args.output/'settings.json').write_text(json.dumps({'training':settings,'robot_config':config},indent=2)+'\n')
    save_checkpoint(args.output/'initial.pt', model, config, settings)
    print('Collecting PD baseline and optional imitation initialization...',flush=True)
    pd = [evaluate(task_config(config,direction=d)) for d in ['CW','CCW']]
    history = imitate_pd(model, config, args.warmup_steps, args.seed)
    save_checkpoint(args.output/'warmup.pt',model,config,settings)
    score, val = validation_score(model,config)
    best = score
    save_checkpoint(args.output/'best.pt',model,config,dict(settings,selected_epoch=0,validation_score=score))
    metrics = {'warmup_losses':history,'pd_training_speed':pd,
               'validation':[{'epoch':0,'score':score,'results':val}]}
    print(f'Warm-up validation score {score:.6f}; PD RMS {pd[0]["rms_error_deg"]}',flush=True)
    optimizer = torch.optim.Adam(model.parameters(),lr=args.learning_rate)
    start = time.perf_counter()
    for epoch in range(1,args.epochs+1):
        loss = train_epoch(model,config,optimizer,chunk_steps)
        score,val = validation_score(model,config)
        metrics['validation'].append({'epoch':epoch,'training_loss':loss,'score':score,'results':val})
        if score < best:
            best = score
            save_checkpoint(args.output/'best.pt',model,config,dict(settings,selected_epoch=epoch,validation_score=score))
        (args.output/'training_metrics.json').write_text(json.dumps(metrics,indent=2)+'\n')
        print(f'Epoch {epoch:02}: training loss {loss:.6f}; validation {score:.6f}; best {best:.6f}',flush=True)
    save_checkpoint(args.output/'last.pt',model,config,settings)
    selected,checkpoint = load_checkpoint(args.output/'best.pt',config)
    warmup,_ = load_checkpoint(args.output/'warmup.pt',config)
    initial,_ = load_checkpoint(args.output/'initial.pt',config)
    evaluation = []
    # These scenarios never select the checkpoint. Speed 4 is held out by default.
    test_speeds = list(dict.fromkeys([args.phase_step_deg,4,1]))
    for speed in test_speeds:
        for direction in ['CW','CCW']:
            cfg = task_config(config,phase_step=speed,direction=direction)
            for label,policy in [('pd',None),('rnn',selected)]:
                stem=f'{label}_step{speed}_{direction.lower()}'
                result=evaluate(cfg,policy,csv_path=args.output/(stem+'.csv'),plot_path=args.output/(stem+'.svg'))
                evaluation.append({'controller':label,**result})
                print(f'Test {stem}: RMS deg {result["rms_error_deg"]}; contacts {result["contact_steps"]}',flush=True)
    ablation=[]
    for label,policy in [('initial',initial),('warmup',warmup),('bptt_selected',selected)]:
        result=evaluate(task_config(config),policy)
        ablation.append({'controller':label,**result})
    summary={'training':settings,'selected_epoch':checkpoint['training']['selected_epoch'],
             'elapsed_training_s':time.perf_counter()-start,'evaluation':evaluation,'initialization_ablation':ablation,
             'checkpoint_sha256':hashlib.sha256((args.output/'best.pt').read_bytes()).hexdigest(),
             'limitations':['One simulation seed, uncalibrated physical parameters.',
                           'Deterministic encoder feedback only; no hardware transfer claim.',
                           'State/hidden gradients truncated at chunk boundaries.',
                           'Optional imitation initialization is reported separately from BPTT.']}
    (args.output/'summary.json').write_text(json.dumps(summary,indent=2)+'\n')
    print(f'Saved checkpoint and comparison results to {args.output}',flush=True)


if __name__=='__main__':
    main()
