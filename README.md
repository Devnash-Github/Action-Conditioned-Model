# Action-Conditioned World Model for GridWorld Navigation

A hands-on project exploring how a learned world model can predict environment dynamics and support goal-directed planning in a 2D GridWorld.

In this project, I study a model-based approach to navigation: a neural network learns how the environment changes in response to an action, and a planner uses those learned predictions to find a route to a goal. The implementation combines a convolutional encoder, an action-conditioned latent transition predictor, an auxiliary position decoder, and a Breadth-First Search (BFS) planner.

My focus with this project is to understand the complete pipeline — from generating environment data and training a predictive model to using its predictions for planning and evaluating the results.

> **Project scope:** This is a controlled 2D GridWorld experiment. It demonstrates learned state-transition prediction and planning; it is not a complete physical-robotics system or a general-purpose world model.

![Project results](assets/result.png)

## Table of contents

- [Overview](#overview)
- [The problem](#the-problem)
- [How the system works](#how-the-system-works)
- [Architecture](#architecture)
- [Environment and observations](#environment-and-observations)
- [World model](#world-model)
- [Training objective](#training-objective)
- [Planning with the learned model](#planning-with-the-learned-model)
- [Repository structure](#repository-structure)
- [Tech stack](#tech-stack)
- [Installation](#installation)
- [Run the project](#run-the-project)
- [Training options](#training-options)
- [Evaluation and metrics](#evaluation-and-metrics)
- [Tests](#tests)
- [Limitations and possible improvements](#limitations-and-possible-improvements)
- [Concepts explored](#concepts-explored)
- [Acknowledgements](#acknowledgements)

## The problem

The task is grid navigation:

- The environment is an 8 × 8 grid.
- A randomly generated horizontal or vertical wall divides the grid, with one randomly placed gap.
- The agent starts in a free cell.
- The goal is placed in a different free cell.
- The agent must reach the goal without crossing walls or leaving the grid.

The project investigates this question:

**Can a neural network learn the environment's action-conditioned transition dynamics well enough that a conventional search algorithm can use its predictions to navigate?**

## How the system works

The project has two main stages.

### 1. Training stage

- Generate training examples from randomly generated grid worlds.
- Encode each observation with a CNN.
- Combine the current latent representation with an embedding of the action.
- Predict the latent representation of the next observation.
- Train the prediction using a JEPA-style latent prediction objective.
- Use an auxiliary position-prediction task to make the latent representation useful for navigation.

The default training configuration uses 80,000 uniformly sampled one-step transitions and 12 epochs.

### 2. Planning and evaluation stage

- Load the trained model in evaluation mode.
- For the current maze and goal, create one observation for each of the 64 possible agent cells.
- Predict the next cell for each cell-action pair.
- Construct a 64 × 4 learned transition table.
- Run BFS on that table to find a shortest predicted route.
- Execute the first action in the real GridWorld and replan on the next step.
- Compare performance against random actions and an oracle BFS planner that uses the true environment dynamics.

## Architecture

![System architecture](assets/architecture.png)

The high-level data flow is:

```text
GridWorld observations
        |
        v
   CNN Encoder
        |
        v
 Current latent state (z_t) <------ Action
        |                              |
        +---------- Predictor <--------+
                       |
                       v
              Predicted latent (z_t+1)
                       |
                       v
                Position Head
                       |
                       v
             Predicted next grid cell
                       |
             Repeat for every cell
              and every action
                       |
                       v
           Learned transition table
                       |
                       v
                  BFS planner
                       |
                       v
             First action to execute
                       |
                       v
             Updated GridWorld state
                       |
                       +---- Replan
```

## Environment and observations

The environment implementation is in `src/data.py`.

### Observation format

Each observation is a NumPy array with shape:

```text
(3, 8, 8)
```

It contains three channels:

| Channel | Contents |
|---|---|
| 0 | Agent location (one-hot grid) |
| 1 | Wall locations |
| 2 | Goal location (one-hot grid) |

The observation is converted to a PyTorch tensor before being passed to the neural network.

### Action space

The action IDs are:

| Action ID | Action | Grid movement |
|---:|---|---|
| 0 | Up | (-1, 0) |
| 1 | Down | (+1, 0) |
| 2 | Left | (0, -1) |
| 3 | Right | (0, +1) |

If a proposed move is outside the grid or enters a wall, the agent stays in the same cell.

### Cell indexing

The grid uses row-major indexing:

```python
cell_index = row * GRID_SIZE + column
```

For an 8 × 8 grid, cell indices range from 0 to 63. The helper functions `cell_to_idx` and `idx_to_cell` convert between row/column coordinates and a single cell index.

### Dataset implementations

`src/data.py` provides two dataset options:

- `UniformTransitionDataset`: creates independent one-step examples by sampling a new wall layout, agent cell, goal cell, and action for each example. This is the default training dataset and provides broad coverage of state-action combinations.
- `TrajectoryDataset`: creates short synthetic trajectories in a sampled world. Each trajectory contains a sequence of observations, random actions, and agent positions.

The default command uses `UniformTransitionDataset` with 80,000 samples. Although the loss function supports sequences of transitions, the default uniform dataset has a sequence length of one transition.

## World model

The neural network is implemented in `src/model.py`.

### 1. Encoder

The encoder maps a three-channel grid observation into a 128-dimensional latent vector.

It consists of:

- Three convolutional layers with ReLU activations.
- A flattening operation.
- Fully connected layers that produce the latent representation.

The CNN extracts spatial features from the agent, walls, and goal. The latent vector is a compact learned representation of the observation.

### 2. Action-conditioned predictor

The predictor estimates the next latent state using both the current latent vector and the selected action.

The action is first converted into a 32-dimensional embedding using `nn.Embedding`. That embedding is concatenated with the 128-dimensional latent vector and passed through an MLP.

Conceptually:

```text
Current observation ----> Encoder ----> z_t
                                           \
                                            Concatenate --> MLP --> z_pred(t+1)
                                           /
Action ----------------> Action embedding
```

The predictor learns:

\[
\hat{z}_{t+1} = f_\theta(z_t, a_t)
\]

where:

- \(z_t\) is the current latent representation.
- \(a_t\) is the selected action.
- \(f_\theta\) is the learned predictor.
- \(\hat{z}_{t+1}\) is the predicted next latent representation.

### 3. Position head

The position head maps a latent vector to 64 logits, one for each grid cell. The highest-scoring cell is treated as the predicted agent position.

This auxiliary task grounds the latent representation in a quantity the planner needs: the agent's grid location.

### Combined model

`WorldModel` groups the encoder, predictor, and position head into one PyTorch module. Its methods support encoding observations, predicting a latent transition, and decoding a position.

## Training objective

The training loss is implemented in `src/losses.py`.

The total objective combines four terms:

\[
L = w_p L_{\text{pred}} +
w_v L_{\text{var}} +
w_c L_{\text{cov}} +
w_s L_{\text{pos}}
\]

The default weights are:

| Term | Default weight | Purpose |
|---|---:|---|
| Latent prediction | 1.0 | Makes the predicted next latent close to the encoded next observation |
| Variance regularization | 1.0 | Discourages latent dimensions from becoming constant |
| Covariance regularization | 0.04 | Discourages redundant correlations between latent dimensions |
| Position classification | 1.0 | Trains the position head to identify the agent's cell |

### Latent prediction loss

The predictor's output is compared with the encoder representation of the actual next observation using mean squared error (MSE).

The target representation is detached from gradient computation (stop-gradient) for this prediction comparison.

### Variance and covariance regularization

These terms are inspired by VICReg-style regularization:

- The variance term encourages latent dimensions to retain variation across a batch.
- The covariance term penalizes off-diagonal covariance, encouraging less redundant dimensions.

They help reduce representation collapse, where the encoder could otherwise produce uninformative, nearly constant representations.

### Position loss

The position head is trained with cross-entropy against the true agent cell index.

The loss function supports a batch of trajectories and aggregates prediction signals across their transitions. With the default uniform dataset, each item contains one transition.

## Planning with the learned model

Planning is implemented in `src/planner.py`.

### Building the learned transition table

For a fixed wall layout and goal:

1. Generate 64 observations, one for each possible agent position.
2. Encode all 64 observations with the trained encoder.
3. For each of the four actions, run the predictor.
4. Pass each predicted latent through the position head.
5. Take the highest-scoring position as the predicted next cell.

The result is a table:

\[
T[s,a] = \text{predicted next cell}
\]

where \(s\) is the current cell and \(a\) is the action.

The table has shape:

```text
(64, 4)
```

### Breadth-First Search

BFS searches the graph represented by the learned transition table. It explores transitions level by level and returns the first action on a shortest predicted path from the current cell to the goal.

### Replanning after each action

The planner executes only the first action of the computed path. The environment is then stepped, and a new plan is calculated from the updated state.

This is a receding-horizon strategy, commonly called Model Predictive Control (MPC) in this setting.

### Fallback behavior

If BFS does not return an action, `plan_action` uses a Manhattan-distance greedy fallback that chooses a legal neighboring move with a smaller Manhattan distance to the goal when one is available.

## Repository structure

```text
gridworld-world-model/
├── .github/
│   └── workflows/
│       └── ci.yml              # Continuous-integration workflow
├── assets/
│   ├── architecture.png        # Architecture diagram
│   └── result.png              # Result visualization
├── scripts/
│   └── make_viz.py             # Generates result and architecture visualizations
├── src/
│   ├── __init__.py
│   ├── data.py                 # GridWorld, observations, actions, datasets
│   ├── losses.py               # World-model training losses
│   ├── model.py                # Encoder, predictor, position head, WorldModel
│   └── planner.py              # Learned transitions, BFS, baselines, evaluation
├── tests/
│   ├── __init__.py
│   ├── test_data.py             # Environment and dataset tests
│   ├── test_losses.py           # Loss-function tests
│   └── test_planner.py          # BFS and fallback tests
├── train.py                    # Training and evaluation entry point
├── requirements.txt            # Runtime dependencies
├── pyproject.toml              # Package, tooling, and pytest configuration
├── LICENSE
└── README.md
```

## Tech stack

| Technology | Use |
|---|---|
| Python 3.10+ | Main programming language |
| PyTorch | Neural network implementation, optimization, and tensor operations |
| NumPy | Grid representation, random sampling, and numerical operations |
| Matplotlib | Visualization generation |
| tqdm | Training progress display |
| pytest | Unit testing |
| Ruff | Python linting (development extra) |

## Installation

### Prerequisites

- Python 3.10 or later
- `pip`
- A terminal (PowerShell, Command Prompt, macOS Terminal, or Linux shell)

### 1. Clone the repository

```bash
git clone https://github.com/Mathos34/gridworld-world-model.git
cd gridworld-world-model
```

### 2. Create and activate a virtual environment

**Windows PowerShell:**

```powershell
python -m venv .venv
.venv\Scripts\Activate.ps1
```

**Windows Command Prompt:**

```bat
python -m venv .venv
.venv\Scripts\activate.bat
```

**macOS / Linux:**

```bash
python3 -m venv .venv
source .venv/bin/activate
```

### 3. Install dependencies

```bash
python -m pip install --upgrade pip
pip install -r requirements.txt
```

For development and tests:

```bash
pip install -e ".[dev]"
```

## Run the project

Run training and evaluation with the default configuration:

```bash
python train.py
```

The default run:

- Builds 80,000 uniformly sampled one-step transitions.
- Trains for 12 epochs.
- Uses a batch size of 128 and learning rate of 0.001.
- Runs on CPU (the current training script explicitly selects CPU).
- Evaluates the planner, random baseline, and oracle BFS baseline over 200 episodes.
- Saves the trained model and metrics in the `runs/` directory.

Expected output files:

```text
runs/
├── world_model.pt
└── metrics.json
```

Generate visualizations after training:

```bash
python scripts/make_viz.py
```

The visualization script reads the training metrics and checkpoint from the run output directory and generates the project figures in `assets/`. Run training first so the expected output files exist.

## Training options

`train.py` exposes command-line arguments:

| Argument | Default | Description |
|---|---:|---|
| `--data` | `uniform` | Dataset type: `uniform` or `traj` |
| `--n-samples` | `80000` | Number of samples for uniform data |
| `--n-traj` | `8000` | Number of trajectories for trajectory data |
| `--traj-len` | `8` | Number of transitions per trajectory |
| `--epochs` | `12` | Training epochs |
| `--batch-size` | `128` | Batch size |
| `--lr` | `0.001` | Adam learning rate |
| `--eval-episodes` | `200` | Number of evaluation episodes |
| `--out` | `runs` | Output directory |

Examples:

Train with fewer uniform samples:

```bash
python train.py --data uniform --n-samples 20000 --epochs 5
```

Train using synthetic trajectories:

```bash
python train.py --data traj --n-traj 8000 --traj-len 8 --epochs 12
```

Use a different output directory:

```bash
python train.py --out experiment_01
```

## Evaluation and metrics

The training script evaluates three approaches on the same seeded set of randomly generated episodes:

1. **Learned-world-model BFS:** plans using transitions predicted by the trained neural network.
2. **Oracle BFS:** plans using the true GridWorld transition rules. This is a reference for what BFS can achieve when the dynamics are known.
3. **Random actions:** selects actions uniformly at random.

The repository's existing README reports the following results for its documented experiment:

| Metric | Reported value |
|---|---:|
| Learned-world-model BFS success rate | **93.5%** |
| Oracle BFS success rate | **100.0%** |
| Random-action success rate | **24.5%** |
| Average steps to goal (planner, as reported) | **9.4** |
| Final latent prediction MSE | **0.080** |
| Final position cross-entropy | **0.0001** |
| Model parameters | **1.30 million** |

These are previously reported experiment results, not a guarantee that every run will reproduce the same numbers. Results can depend on the code version, random seeds, dependencies, and training configuration. The oracle result is a baseline using known environment dynamics, not a learned model.

The training script writes detailed metrics and per-epoch loss history to `runs/metrics.json`.

## Tests

Run the test suite from the repository root:

```bash
pytest
```

The tests cover environment and dataset behavior, loss calculations, and planner behavior including BFS path selection and fallback movement.

## Limitations and possible improvements

This project is intentionally small and uses a highly structured environment. Some useful next steps are:

- Evaluate across more random seeds and larger episode sets.
- Add held-out environment layouts to measure generalization.
- Track transition prediction accuracy separately for free moves, wall collisions, and boundary collisions.
- Compare latent prediction quality with direct next-position prediction.
- Add explicit checkpoint loading and inference commands.
- Add GPU selection as a configurable training option.
- Explore longer-horizon prediction and measure how errors accumulate.
- Compare BFS with other planning algorithms in larger or weighted environments.
- Extend the environment to multiple wall segments, dynamic obstacles, larger grids, or partial observations.

## Concepts explored

- Model-based reinforcement learning
- World models and learned environment dynamics
- Action-conditioned prediction
- Convolutional neural networks
- Latent representations
- JEPA-style stop-gradient prediction
- VICReg-inspired variance and covariance regularization
- Auxiliary classification objectives
- Breadth-First Search
- Model Predictive Control / receding-horizon planning
- Simulation-based evaluation and baselines
