<h1 align="center">PPO Robot Navigation</h1>

<p align="center">
  <b>A differential-drive robot that learns to reach goals through cluttered worlds from 24 range readings, trained with a from-scratch PPO implementation and compared with a tuned potential-field controller on 1,500 unseen worlds</b>
</p>

<p align="center">
  <img alt="Python" src="https://img.shields.io/badge/Python-3.12-3776AB?logo=python&logoColor=white">
  <img alt="PyTorch" src="https://img.shields.io/badge/PyTorch-PPO%20from%20scratch-EE4C2C?logo=pytorch&logoColor=white">
  <img alt="NumPy" src="https://img.shields.io/badge/NumPy-vectorised%20simulator-013243?logo=numpy&logoColor=white">
  <img alt="tests" src="https://github.com/Profesor47/ppo-robot-navigation/actions/workflows/tests.yml/badge.svg">
</p>

<p align="center"><img src="assets/ppo_navigation.gif" width="100%" alt="Four episodes of the learned policy: lidar beams in orange, path in blue, goal as a green star"></p>

---

The robot sees what a small rover with a 2D lidar would see: 24 range beams, the distance and bearing to the goal, and its own velocity. It outputs a forward speed and a turn rate. Nothing else is given to it, neither a map nor a planner. The policy is a pair of 128-unit MLPs trained with Proximal Policy Optimisation (Schulman et al., 2017), written from scratch in about 250 lines of PyTorch, and the simulator is a vectorised NumPy environment that steps 32 worlds at once.

## Results

Each controller was run on the same 500 unseen worlds at each of three obstacle densities (evaluation seeds differ from every seed used in training and tuning). PPO figures are the mean ± standard deviation over three independently trained policies.

| Obstacles | Controller | Success | Collision | Time-out | SPL |
|---|---|---|---|---|---|
| 4 (sparse) | Random actions | 2.8 % | 97.2 % | 0.0 % | 0.024 |
| | Potential field (tuned) | 89.6 % | 0.0 % | 10.4 % | 0.872 |
| | **PPO** | **98.7 ± 0.6 %** | 0.5 ± 0.1 % | 0.8 ± 0.6 % | **0.966 ± 0.008** |
| 8 (medium) | Random actions | 0.0 % | 100 % | 0.0 % | 0.000 |
| | Potential field (tuned) | 65.4 % | 0.0 % | 34.6 % | 0.619 |
| | **PPO** | **95.7 ± 0.5 %** | 2.1 ± 0.2 % | 2.2 ± 0.3 % | **0.924 ± 0.005** |
| 14 (dense) | Random actions | 0.4 % | 99.6 % | 0.0 % | 0.004 |
| | Potential field (tuned) | 21.2 % | 0.0 % | 78.8 % | 0.198 |
| | **PPO** | **83.6 ± 3.4 %** | 8.2 ± 1.1 % | 8.2 ± 4.4 % | **0.807 ± 0.028** |

SPL is success weighted by path length (Anderson et al., 2018): a successful episode scores the ratio of the straight-line distance to the distance actually driven, and a failure scores zero. The full results, including time to goal and the per-seed numbers, are in [`results/evaluation.json`](results/evaluation.json).

The two controllers fail in different ways. The potential field never touches an obstacle, but in dense worlds it stops in a local minimum, where the pull of the goal and the push of the obstacles cancel, and it stays there until the episode times out. PPO learned to steer around such traps; it pays for this with occasional collisions, 8 % in the densest worlds. Both effects are visible below, on dense worlds where the two controllers disagree (the maps are the first eight such cases in a fixed evaluation batch, not a hand-picked selection).

<p align="center"><img src="assets/trajectories_dense.png" width="100%" alt="PPO and potential-field paths on eight dense worlds"></p>

## Training

<p align="center"><img src="assets/learning_curves.png" width="90%" alt="Success and collision rate during training for three seeds"></p>

Each policy was trained for 3 million environment steps (366 updates of 8,192 steps), which took about 21 minutes on a laptop CPU. Training worlds contain between 2 and 14 obstacles, drawn at random for every episode. All three seeds converge to a training success rate between 95 % and 97 %, and the spread between them stays narrow throughout.

| Component | Choice |
|---|---|
| Policy | Gaussian over two actions with a learned, state-independent standard deviation; tanh MLP 29 → 128 → 128 → 2 |
| Value function | separate tanh MLP 29 → 128 → 128 → 1 with a clipped value loss |
| Advantages | GAE with γ = 0.99 and λ = 0.95; episodes cut by the time limit are bootstrapped from the value of their last state, and only real terminations (goal or collision) stop the return |
| Optimisation | 10 epochs of minibatches of 2,048, clip range 0.2, Adam at 3 × 10<sup>-4</sup> decayed linearly to zero, gradient norm clipped at 0.5 |
| Inputs | running mean and variance normalisation of observations |
| Reward | 2 × progress towards the goal per step, −0.005 per step, a small penalty within 0.3 m of an obstacle, +10 on reaching the goal, −10 on a collision |

Treating time-outs correctly matters here. An episode that runs out of time has not ended in the sense of the task, so its last value must be bootstrapped, whereas a collision is a true terminal state. Mixing the two teaches the value function that the clock is part of the state. An earlier version of `compute_gae` let the advantage of a finished episode leak into the next one at this boundary; [`tests/test_navrl.py`](tests/test_navrl.py) now checks the function on a hand-computed example that contains a time-out.

## The baseline

The potential field (Khatib, 1986) in [`baselines.py`](src/navrl/baselines.py) uses exactly the same observations as the policy: every beam shorter than a cut-off distance pushes the robot away, and the goal pulls it forward. Its three gains were chosen by a grid search over 36 combinations on 900 separate tuning worlds, so the comparison is with the best version of the controller that this search could find and not with an arbitrary setting.

## Reproducing

```bash
pip install -r requirements.txt
cd src
python -m navrl.ppo --steps 3000000 --seed 0 --out ../runs/ppo_seed0     # repeat for seeds 1 and 2
python -m navrl.evaluate --runs ../runs --episodes 500 --out ../results
python -m navrl.viz --runs ../runs --results ../results --out ../assets
cd .. && PYTHONPATH=src pytest -q tests
```

The trained policies are included in [`runs/`](runs), so the evaluation and the figures can be reproduced without training.

## Layout

```text
src/navrl/
  env.py         vectorised differential-drive simulator with range sensing
  ppo.py         PPO: rollout buffer, GAE, clipped objectives, training loop
  baselines.py   random and potential-field controllers
  evaluate.py    fixed evaluation worlds, metrics, potential-field tuning
  viz.py         learning curves, trajectory plots, GIF
tests/           ray casting, collisions, determinism, GAE, normalisation
runs/            trained policies and training histories (3 seeds)
results/         evaluation.json
```

## Limitations

The simulator is kinematic: there is no inertia, wheel slip or sensor noise, and the obstacles are static circles. A policy trained here would need domain randomisation, or fine-tuning on the real platform, before it could drive a physical rover. The potential field is a deliberately simple classical baseline; a sampling-based planner with a map would solve more of the dense worlds, but it would also need information that the learned policy does not receive.

## References

- Schulman, J., Wolski, F., Dhariwal, P., Radford, A. and Klimov, O. (2017). Proximal policy optimization algorithms. arXiv:1707.06347.
- Schulman, J., Moritz, P., Levine, S., Jordan, M. and Abbeel, P. (2016). High-dimensional continuous control using generalized advantage estimation. *ICLR*.
- Anderson, P. et al. (2018). On evaluation of embodied navigation agents. arXiv:1807.06757.
- Khatib, O. (1986). Real-time obstacle avoidance for manipulators and mobile robots. *International Journal of Robotics Research*, 5(1), 90-98.
