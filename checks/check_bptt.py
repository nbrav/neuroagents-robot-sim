"""Check native physics parity, transition gradients and closed-loop recurrent BPTT."""
from copy import deepcopy
import tempfile
from pathlib import Path
import mujoco
import numpy as np
import torch
from controllers.rnn import MotorRNN, RNNController,save_checkpoint,load_checkpoint
from simulation.replica import ReplicaExperiment,load_config
from training.dynamics import NativePlant,step
from training.task import references,feedback


def main():
    torch.set_num_threads(1);torch.manual_seed(7)
    cfg=load_config();e=ReplicaExperiment(cfg);plant=NativePlant(cfg)
    state=torch.tensor(np.r_[e.d.qpos,e.d.qvel],dtype=torch.float64,requires_grad=True)
    torque=torch.tensor([.02,.1],dtype=torch.float64,requires_grad=True)
    assert torch.autograd.gradcheck(lambda x,u:step(x,u,plant),(state,torque),eps=1e-6,atol=1e-5,rtol=1e-3)
    refs,_=references(e)
    # The new backward-capable physics must reproduce the original PD trajectory.
    x=state.detach().numpy().copy()
    for i in range(1000):
        e.step()
        x,_,_=plant.advance(x,e.d.ctrl)
        np.testing.assert_allclose(x,np.r_[e.d.qpos,e.d.qvel],atol=2e-10,rtol=0)
    e=ReplicaExperiment(cfg);model=MotorRNN.from_config(cfg)
    def objective():
        x=torch.tensor(np.r_[e.d.qpos,e.d.qvel],dtype=torch.float64)
        h=model.initial_hidden()
        for i in range(30):
            q,v=feedback(x,e)
            u,h=model(model.normalize(refs[i]+.05,q,v),h)
            x=step(x,u,plant)
        return x[2:].square().sum()+x[:2].square().sum()
    loss=objective();loss.backward()
    for parameter,index in [(model.readout.bias,(0,)),(model.input_layer.weight,(0,0)),
                            (model.recurrent.weight,(0,0))]:
        analytical=float(parameter.grad[index]);epsilon=1e-5
        with torch.no_grad():parameter[index]+=epsilon
        plus=float(objective().detach())
        with torch.no_grad():parameter[index]-=2*epsilon
        minus=float(objective().detach())
        with torch.no_grad():parameter[index]+=epsilon
        numerical=(plus-minus)/(2*epsilon)
        np.testing.assert_allclose(analytical,numerical,atol=1e-6,rtol=1e-3)
    assert abs(float(model.readout.bias.grad[0]))>1e-5
    controller=RNNController(model)
    a=ReplicaExperiment(cfg,controller=controller)
    for _ in range(100):a.step()
    with tempfile.TemporaryDirectory() as directory:
        p=Path(directory)/'checkpoint.pt';save_checkpoint(p,model,cfg,{'test':True})
        loaded,_=load_checkpoint(p,cfg);b=ReplicaExperiment(cfg,controller=RNNController(loaded))
        for _ in range(100):b.step()
        np.testing.assert_array_equal(a.records,b.records)
        changed=deepcopy(cfg);changed['axes'][0]['gear_ratio']=4
        try:load_checkpoint(p,changed)
        except ValueError:pass
        else:raise AssertionError('Mismatched physical checkpoint accepted')
    cfg['axes'][0]['encoder_step_motor_deg']=.1
    try:NativePlant(cfg)
    except ValueError:pass
    else:raise AssertionError('Unmodeled nondifferentiable encoder accepted')
    print('PASS: native plant parity, dynamics gradcheck, recurrent closed-loop BPTT, checkpoint replay and configuration guards')


if __name__=='__main__':main()
