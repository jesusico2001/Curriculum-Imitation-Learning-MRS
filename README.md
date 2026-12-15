# Curriculum Imitation Learning of Distributed Multi-Robot Navigation Policies

This repository implements a *Curriculum Learning* (CL) framework for learning distributed multi-robot control policies by imitation. A **teacher** schedules the difficulty of the training trajectories (their time horizon) and fragments the expert demonstrations to match it, while a **student** neural network learns the policy. It includes expert data generation for several scenarios, four architectures (MLP, GNN, GNNSA, LEMURS) and an evaluation pipeline to compare training with and without CL.

<p float="left">
<img src="figures/FS.gif" width="49%">
<img src="figures/flocking.gif" width="49%">
</p>

## Installation

Python 3 with:

```
torch torchdiffeq numpy matplotlib pyyaml similaritymeasures torchlens imageio
```

The VMAS scenarios also need:

```
vmas benchmarl torchrl gymnasium shapely
```

## Usage

> [!IMPORTANT]
> Run everything from the **`code/`** directory. All paths are relative to it.

### 1. Write a config

A whole experiment is described by one YAML file. All the keys below are required (more examples in `code/Training/configs/`):

```yaml
general:
  epochs: 5000
  train_size: 5000
  val_size: 1000
  test_size: 1000
  seed_data: 42
  seed_train: 42
  early_stopping: false
  device: cuda:0
task:
  type: navigation          # scenario, see below
  lib: VMAS                 # RealSystem | VMAS
  num_agents: 10
  episode_difficulty: 100   # length (time steps) of the expert trajectories
  robot_obs_noise: 0        # noise on the robot observations
  action_noise_factor: 0    # noise on the actions
learn_system:
  type: LEMURS              # MLP | GNN | GNNSA | LEMURS
  depth: 3
  open_loop: true           # true: VMAS scenarios, false: RealSystem scenarios
  action_loss: false        # loss on actions instead of on states
  learning_rate: 0.005
teacher:
  type: babysteps           # babysteps | online
  max_difficulty: 50
  difficulty_resolution: 10
  difficulty_grouper: steps
  interval_policy: fixed
  interval_parameter: 200
  increment_policy: fixed
  increment_parameter: 1
  old_task_quota: 0.3
```

### 2. Generate the data, train and evaluate

From a Python script in `code/`:

```python
from DatasetGenerator.GeneratorBuilder import GeneratorBuilder
from TrainEvalConfig import TrainEval

config = "Training/configs/VMAS_navigation.yaml"
changes = {"task.num_agents": 6, "general.device": "cuda:1"}  # optional overrides

GeneratorBuilder(config, changes).generateTrainValTest()  # train/val/test datasets
TrainEval(config, changes)                                # training + full evaluation
```

Any config value can be overridden with a dotted key, as in `changes`. To only train, use `Training.TrainingAgent.TrainingAgent(config, changes).trainingLoop()`.

### 3. Results

Everything is saved in `code/saves/`, in folders named after the configuration:

| Folder | Content |
|---|---|
| `datasets/` | Expert demonstrations (and the BenchMARL experts of the VMAS scenarios) |
| `checkpoints/` | Trained models |
| `history/` | Training and validation losses, difficulty evolution |
| `evaluation/` | Plots, metrics and trajectory videos |

## Configuration

### `general`: training

Number of `epochs`, dataset sizes and seeds, `early_stopping` and the `device`.

### `task`: scenario

| `lib` | `type` | Expert |
|---|---|---|
| `RealSystem` | `FS` (Fixed Swapping), `TVS` (Time-Varying Swapping), `Flocking` | Analytical controller |
| `VMAS` | `navigation`, `balance`, `passage` | MAPPO policy trained with [BenchMARL](https://github.com/facebookresearch/BenchMARL) |
| `VMAS` | `mall` | High-level planner + RRT* + potential fields |

- **RealSystem** scenarios are simulated by integrating the robot dynamics (`open_loop: false`).
- **VMAS** scenarios run in the [VMAS](https://github.com/proroklab/VectorizedMultiAgentSimulator) simulator (`open_loop: true`). If no trained MAPPO expert exists for the config, one is trained automatically before generating the data (settings in `DatasetGenerator/config_benchmarl/experiment_VMAS.yaml`).
- **Mall** is a custom VMAS scenario where robots move through a mall-like map. The expert visits a sequence of regions, plans paths with RRT* and follows them with potential fields.

To look at the custom scenarios, `python Task/VMAS/Mall/MallScenario.py` and `python Task/VMAS/PassageScenario.py` open them for manual control, and `python Task/VMAS/Mall/runScenario.py` saves a GIF of the mall with random actions.

### `learn_system`: student

The architecture (`type`) and its `depth`, the `learning_rate`, and whether the loss is computed on the trajectories or on the actions (`action_loss`).

### `teacher`: curriculum

Difficulty is the time horizon of the training trajectories, from `difficulty_resolution` up to `max_difficulty`, in steps of `difficulty_resolution`.

- **`babysteps`** raises the difficulty one level at a time. `interval_policy` (time between raises) and `increment_policy` (size of each raise) can be `fixed`, `linear` or `modulated`, set through their `*_parameter`. `old_task_quota` is the fraction of each batch kept for easier difficulties.
- **`online`** adapts the difficulty distribution from the validation losses, using a `reward` (`l2loss`, `l2gain` or `l2totalgain`) and a `learning_rate`.

Ready-made teachers are in `Training/configs/teachers/`. The `noCL_*` presets are the non-curriculum baselines: a `babysteps` teacher that never changes the difficulty.

## License

This project is licensed under the MIT License - see the LICENSE file for details.
