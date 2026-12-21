import numpy as np
import torch
from dqn_cartpole import ReplayBuffer, DQN, train_batch

def test_replay_buffer_shapes():
    memory=ReplayBuffer(10,seed=1)
    for i in range(8):
        memory.push(np.ones(4)*i,i%2,1.0,np.ones(4)*(i+1),False)
    s,a,r,ns,d=memory.sample(4)
    assert s.shape==(4,4) and ns.shape==(4,4)
    assert a.shape==(4,) and r.shape==(4,) and d.shape==(4,)

def test_dqn_output_shape():
    model=DQN(4,2,(64,32))
    out=model(torch.zeros((5,4)))
    assert out.shape==(5,2)

def test_training_update_runs():
    memory=ReplayBuffer(100,seed=2)
    for i in range(80):
        memory.push(np.random.randn(4),i%2,1.0,np.random.randn(4),False)
    online,target=DQN(4,2),DQN(4,2)
    optimizer=torch.optim.Adam(online.parameters(),lr=1e-3)
    loss=train_batch(online,target,optimizer,memory,batch_size=16)
    assert np.isfinite(loss) and loss>=0
