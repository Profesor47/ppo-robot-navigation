"""Evaluate controllers on fixed sets of unseen worlds.

    python -m navrl.evaluate --runs runs --episodes 500 --out results

Each difficulty level uses its own seed, so every controller is tested on
exactly the same worlds. Only the first episode of each world counts.
Metrics: success, collision and time-out rates, mean time to goal and SPL
(success weighted by path length; Anderson et al., 2018), with the straight
start-goal distance as the reference length.
"""

from __future__ import annotations

import argparse
import itertools
import json
from pathlib import Path

import numpy as np

from .baselines import PotentialField, RandomController
from .env import COLLISION, SUCCESS, TIMEOUT, NavEnv
from .ppo import load

LEVELS = {"sparse": 4, "medium": 8, "dense": 14}
EVAL_SEED = {"sparse": 10_001, "medium": 10_002, "dense": 10_003}
TUNE_SEED = 20_000


class PPOController:
    name = "PPO"

    def __init__(self, path: Path):
        self.model, self.rms = load(path)

    def __call__(self, env: NavEnv, obs: np.ndarray) -> np.ndarray:
        return self.model.act(self.rms.normalize(obs), deterministic=True)


def rollout(controller, n_obstacles: int, episodes: int, seed: int, record: bool = False):
    env = NavEnv(episodes, seed=seed, n_obstacles=n_obstacles)
    obs = env.reset()
    start = env.pos.copy()
    straight = np.linalg.norm(env.goal - env.pos, axis=1)
    world = {"obs_c": env.obs_c.copy(), "obs_r": env.obs_r.copy(), "goal": env.goal.copy(), "start": start}
    outcome = np.zeros(episodes, dtype=np.int64)
    steps = np.zeros(episodes, dtype=np.int64)
    path = np.zeros(episodes)
    alive = np.ones(episodes, dtype=bool)
    traj = [start.copy()] if record else None
    while alive.any():
        prev = env.pos.copy()
        act = controller(env, obs)
        obs, _, done, info = env.step(act)
        # final_pos is the position before any automatic reset
        path[alive] += np.linalg.norm(info["final_pos"] - prev, axis=1)[alive]
        steps[alive] += 1
        newly = alive & done
        outcome[newly] = info["outcome"][newly]
        if record:
            p = info["final_pos"].copy()
            p[~alive] = np.nan
            traj.append(p)
        alive &= ~done
    res = {
        "success": float(np.mean(outcome == SUCCESS)),
        "collision": float(np.mean(outcome == COLLISION)),
        "timeout": float(np.mean(outcome == TIMEOUT)),
        "time_to_goal_s": float(np.mean(steps[outcome == SUCCESS]) * env.cfg.dt) if (outcome == SUCCESS).any() else None,
        "spl": float(np.mean((outcome == SUCCESS) * straight / np.maximum(path, straight))),
    }
    if record:
        return res, outcome, np.stack(traj, 1), world
    return res


def tune_potential_field(episodes: int = 300) -> PotentialField:
    """Grid-search the potential-field gains on separate tuning worlds."""
    best, best_score = None, -1.0
    for k_rep, d0, k_w in itertools.product([0.1, 0.25, 0.5, 1.0], [0.8, 1.2, 1.6], [1.0, 1.5, 2.5]):
        pf = PotentialField(k_rep, d0, k_w)
        score = np.mean([rollout(pf, n, episodes, TUNE_SEED + n)["success"] for n in (4, 8, 14)])
        if score > best_score:
            best, best_score = pf, score
    print(f"potential field tuned: k_rep={best.k_rep} d0={best.d0} k_w={best.k_w} (tuning success {best_score:.3f})")
    return best


def main() -> None:
    p = argparse.ArgumentParser()
    p.add_argument("--runs", default="runs")
    p.add_argument("--episodes", type=int, default=500)
    p.add_argument("--out", default="results")
    a = p.parse_args()
    out = Path(a.out)
    out.mkdir(parents=True, exist_ok=True)

    pf = tune_potential_field()
    results = {"episodes_per_level": a.episodes, "levels": LEVELS,
               "potential_field_params": {"k_rep": pf.k_rep, "d0": pf.d0, "k_w": pf.k_w}, "methods": {}}
    for ctrl in (RandomController(0), pf):
        results["methods"][ctrl.name] = {lvl: rollout(ctrl, n, a.episodes, EVAL_SEED[lvl]) for lvl, n in LEVELS.items()}
        print(ctrl.name, {k: round(v["success"], 3) for k, v in results["methods"][ctrl.name].items()})

    per_seed = []
    for ck in sorted(Path(a.runs).glob("ppo_seed*/policy.pt")):
        ctrl = PPOController(ck)
        per_seed.append({lvl: rollout(ctrl, n, a.episodes, EVAL_SEED[lvl]) for lvl, n in LEVELS.items()})
        print(ck.parent.name, {k: round(v["success"], 3) for k, v in per_seed[-1].items()})
    agg = {}
    for lvl in LEVELS:
        agg[lvl] = {}
        for m in ("success", "collision", "timeout", "time_to_goal_s", "spl"):
            vals = [s[lvl][m] for s in per_seed if s[lvl][m] is not None]
            agg[lvl][m] = float(np.mean(vals))
            agg[lvl][m + "_std"] = float(np.std(vals))
    results["methods"]["PPO"] = agg
    results["ppo_per_seed"] = per_seed
    (out / "evaluation.json").write_text(json.dumps(results, indent=2))
    print("saved", out / "evaluation.json")


if __name__ == "__main__":
    main()
