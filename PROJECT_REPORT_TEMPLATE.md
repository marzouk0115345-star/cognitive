# The Curious CartPole — Mastering Balance with Q-Learning
## Project Report

**Course:** Computational Cognitive Science  
**Instructor:** Prof. Alaa E. Abdel-Hakim  
**Team members:** [Add names]  
**Date:** [Add date]

> Complete every bracketed field using your own measured output. Do not invent results.

## 1. Introduction and Problem Statement
CartPole-v1 is a control task in which an agent must keep a pole balanced on a moving cart. The observation contains four continuous values: cart position, cart velocity, pole angle, and pole angular velocity. The action space contains two discrete actions: push left (0) and push right (1). Each surviving timestep gives a reward of 1, and an episode ends when a failure boundary is crossed or the 500-step time limit is reached.

**Objective:** train a DQN agent to learn a policy that maximizes episode return.

## 2. Methodology
### 2.1 Markov Decision Process
Describe state, action, reward, transition, and episode termination for CartPole.

### 2.2 DQN
The online neural network estimates Q(s,a) for each action. A replay buffer stores transitions `(state, action, reward, next_state, done)`. Mini-batches are sampled randomly to reduce correlation between consecutive experiences.

### 2.3 Bellman target
For vanilla DQN:
`y = r + gamma * max_a' Q_target(s', a') * (1 - done)`.
The online network is optimized to reduce the difference between its selected-action Q-value and this target. The target network is periodically synchronized with the online network.

### 2.4 Exploration
Epsilon-greedy chooses a random action with probability epsilon and the current best-valued action otherwise. Epsilon decays from [value] to [value].

### 2.5 Architecture and training configuration
Report actual values from `outputs/config.json`: hidden layers, learning rate, replay capacity, batch size, gamma, target update frequency, number of episodes, and random seed.

## 3. Results
Insert:
- Random-agent baseline histogram.
- Training reward and moving-average curves.
- Validation curve.
- Training loss curve.
- Policy visualization.
- A still/frame or link to the recorded demonstration video.

**Measured results:**  
- Random baseline mean: [value]  
- Final training moving average: [value]  
- Best validation mean: [value]  
- Final greedy evaluation mean and number of episodes: [value]  
- Did the agent meet the selected success criterion? [Explain using measured data.]

## 4. Analysis
### 4.1 Hyperparameter effects
Use `outputs/hyperparameter_results.csv`. Compare learning rates (0.01, 0.001, 0.0001), hidden dimensions (64, 128, 256), and replay capacities (1,000, 10,000, 50,000). Discuss performance and training stability. Include compute/time limitations.

### 4.2 Architecture comparison
Compare Shallow (128,128), Deep (256,128,64), and Wide (512) using `outputs/architecture_results.csv`. State which performed best under the tested conditions and avoid generalizing beyond the experiment.

### 4.3 Exploration versus exploitation
Explain how a high epsilon encourages exploration early in training and a low epsilon increasingly uses learned Q-values. Refer to the epsilon curve and measured rewards.

## 5. Discussion: Cognitive Science Connections
1. **Dopamine and TD error:** temporal-difference prediction errors are computationally analogous to reward-prediction-error signals associated with dopamine. This is a useful analogy, not an identity between a neural network and biological neurons.
2. **Experience replay and memory consolidation:** replaying stored experiences resembles theories in which previously experienced events are reactivated to support learning and memory consolidation. The buffer is not a literal hippocampus.
3. **Exploration and exploitation:** epsilon-greedy balances trying unfamiliar actions with using actions currently estimated to be valuable. Relate this cautiously to curiosity, learning, and habit.
4. **Value-based decision making:** Q-values represent estimated future return for actions; compare this computational value representation with research on value coding in orbitofrontal cortex.
5. **Model-free and model-based learning:** this DQN is model-free because it learns action values without explicitly learning a transition model for planning. Contrast with model-based planning.

**Challenges:** [Document actual issues and fixes.]  
**Limitations:** [Stochasticity, limited seeds, simplified state/action space, hyperparameter compute budget.]  
**Improvements:** [Multiple seeds, Double DQN, prioritized replay, learning-rate scheduling, more systematic evaluation.]

## 6. Conclusion and Code Repository
Summarize what was implemented, measured performance, strongest experiment, and limitations.

**Repository:** [Insert GitHub URL]  
**Reproducibility:** list Python version, package versions, commands, and seed.
