# Curious CartPole - DQN Project

An implementation and experimental evaluation of Deep Q-Network (DQN) reinforcement learning on the Gymnasium `CartPole-v1` environment. The project covers environment validation, training, analysis, hyperparameter experiments, final evaluation, and optional demonstration recording.

## Features

- Baseline CartPole environment checks and reward sampling
- PyTorch DQN training and validation
- Replay buffer, epsilon decay, and neural-network policy implementation
- Training and loss visualization
- Hyperparameter and network architecture experiments
- Final evaluation and policy demonstration recording
- Automated tests for the DQN implementation
- Jupyter notebook walkthrough

## Technologies

- Python 3.10 or 3.11
- PyTorch
- Gymnasium
- NumPy and Pandas
- Matplotlib
- Jupyter
- pytest

## Installation

From the project directory on Windows PowerShell:

```powershell
py -3.11 -m venv .venv
.\.venv\Scripts\Activate.ps1
python -m pip install --upgrade pip
pip install -r requirements.txt
```

If PowerShell blocks virtual-environment activation, permit activation for the current process:

```powershell
Set-ExecutionPolicy -Scope Process -ExecutionPolicy Bypass
.\.venv\Scripts\Activate.ps1
```

## Running the project

Run the stages from the project directory:

```powershell
python 01_environment_baseline.py
python 02_train_dqn.py --episodes 500
python 03_analyze.py
python 04_experiments.py --episodes 200
python -m pytest -q
```

For a faster smoke test:

```powershell
python 02_train_dqn.py --episodes 30
python 04_experiments.py --episodes 30
```

Short runs verify the pipeline but are not sufficient for final experimental evidence.

## Jupyter notebook

```powershell
jupyter notebook
```

Open `CartPole_DQN_Project.ipynb` and run the cells from top to bottom.

## Outputs

Generated artifacts are stored in `outputs/` and are excluded from Git by default. The project scripts may produce rewards and loss CSV files, plots, trained PyTorch checkpoints, and a demonstration GIF or video.

## Notes

Training is stochastic, so results can differ across machines and random seeds. A commonly used Gymnasium CartPole-v1 benchmark for claiming success is an average evaluation reward of 195 over 100 episodes; the environment maximum is 500. FFmpeg may be required for video recording.
