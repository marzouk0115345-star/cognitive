"""Stage 5: full hyperparameter sweep and architecture comparison."""
import argparse, os, csv, itertools
import gymnasium as gym
import numpy as np
from dqn_cartpole import train_dqn, evaluate_agent, DQN

def run_trial(episodes, lr, hidden_dims, buffer_size, seed):
    env, ev = gym.make("CartPole-v1"), gym.make("CartPole-v1")
    model, train, val, losses, eps, cfg = train_dqn(
        env, ev, episodes=episodes, learning_rate=lr, hidden_dims=hidden_dims,
        buffer_capacity=buffer_size, seed=seed, validation_every=max(10, episodes//4)
    )
    mean, _ = evaluate_agent(ev, model, episodes=10, seed=seed+900000)
    env.close(); ev.close()
    best_val = max((v for _, v in val), default=float("nan"))
    return {"learning_rate":lr, "hidden_dims":"x".join(map(str,hidden_dims)),
            "buffer_size":buffer_size, "best_validation":best_val,
            "final_train_mean_20":float(np.mean(train[-20:])),
            "final_eval_mean_10":mean}

def main():
    parser=argparse.ArgumentParser()
    parser.add_argument("--episodes",type=int,default=200)
    parser.add_argument("--seed",type=int,default=42)
    parser.add_argument("--quick",action="store_true",
                        help="Run a small subset for pipeline verification, not final report.")
    args=parser.parse_args()
    os.makedirs("outputs",exist_ok=True)
    lrs=[1e-2,1e-3,1e-4]; dims=[64,128,256]; buffers=[1000,10000,50000]
    combos=list(itertools.product(lrs,dims,buffers))
    if args.quick: combos=[(1e-3,128,10000)]
    results=[]
    for i,(lr,dim,buf) in enumerate(combos,1):
        print(f"\nHyperparameter trial {i}/{len(combos)}: lr={lr}, hidden={dim}, buffer={buf}")
        results.append(run_trial(args.episodes,lr,(dim,dim),buf,args.seed+i))
    with open("outputs/hyperparameter_results.csv","w",newline="") as f:
        w=csv.DictWriter(f,fieldnames=results[0].keys()); w.writeheader(); w.writerows(results)

    architectures={"Shallow":(128,128),"Deep":(256,128,64),"Wide":(512,)}
    arch_results=[]
    for i,(name,architecture) in enumerate(architectures.items(),1):
        print(f"\nArchitecture trial: {name} {architecture}")
        row=run_trial(args.episodes,1e-3,architecture,10000,args.seed+100+i)
        row["architecture"]=name
        arch_results.append(row)
    with open("outputs/architecture_results.csv","w",newline="") as f:
        w=csv.DictWriter(f,fieldnames=arch_results[0].keys()); w.writeheader(); w.writerows(arch_results)
    print("Saved experiment results to outputs/")

if __name__=="__main__": main()
