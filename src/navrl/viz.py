"""Figures and animations for the README.

    python -m navrl.viz --runs runs --results results --out assets
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from matplotlib.patches import Circle

from .baselines import PotentialField
from .env import SUCCESS, NavEnv
from .evaluate import PPOController, rollout

PPO_C, PF_C = "#2a78d6", "#e8590c"
OUT_C = {1: "#1baf7a", 2: "#d6336c", 3: "#868e96"}


def learning_curves(runs: Path, out: Path) -> None:
    hs = [json.loads(p.read_text()) for p in sorted(runs.glob("ppo_seed*/history.json"))]
    n = min(len(h) for h in hs)
    steps = np.array([r["steps"] for r in hs[0][:n]]) / 1e6
    fig, axes = plt.subplots(1, 2, figsize=(11, 3.6))
    for ax, key, title in ((axes[0], "success", "Success rate (last 300 episodes)"),
                           (axes[1], "collision", "Collision rate (last 300 episodes)")):
        v = np.array([[r[key] for r in h[:n]] for h in hs])
        ax.plot(steps, v.mean(0), color=PPO_C, lw=2, label=f"mean of {len(hs)} seeds")
        ax.fill_between(steps, v.min(0), v.max(0), color=PPO_C, alpha=0.2, lw=0, label="min-max")
        ax.set_title(title, fontsize=11)
        ax.set_xlabel("environment steps (millions)")
        ax.set_ylim(0, 1)
        ax.grid(alpha=0.3)
    axes[0].legend(loc="lower right", frameon=False)
    fig.tight_layout()
    fig.savefig(out / "learning_curves.png", dpi=150)
    plt.close(fig)


def _draw_world(ax, world, i, arena):
    ax.add_patch(plt.Rectangle((0, 0), arena, arena, fill=False, lw=1.5, ec="#343a40"))
    for c, r in zip(world["obs_c"][i], world["obs_r"][i]):
        if r > 0:
            ax.add_patch(Circle(c, r, color="#adb5bd"))
    ax.add_patch(Circle(world["goal"][i], 0.35, color="#1baf7a", alpha=0.35))
    ax.plot(*world["goal"][i], marker="*", ms=12, color="#1baf7a")
    ax.plot(*world["start"][i], marker="o", ms=6, color="#343a40")
    ax.set_xlim(-0.1, arena + 0.1)
    ax.set_ylim(-0.1, arena + 0.1)
    ax.set_aspect("equal")
    ax.set_xticks([])
    ax.set_yticks([])


def trajectories(runs: Path, pf: PotentialField, out: Path, n_maps: int = 8, seed: int = 31) -> None:
    ppo = PPOController(sorted(runs.glob("ppo_seed*/policy.pt"))[0])
    _, o_ppo, t_ppo, world = rollout(ppo, 14, 64, seed, record=True)
    _, o_pf, t_pf, _ = rollout(pf, 14, 64, seed, record=True)
    # show maps where the two controllers disagree first: they are the instructive ones
    order = sorted(range(64), key=lambda i: (o_ppo[i] == o_pf[i], i))[:n_maps]
    arena = NavEnv(1).cfg.arena
    fig, axes = plt.subplots(2, n_maps // 2, figsize=(3.1 * n_maps // 2, 7.0))
    for ax, i in zip(axes.flat, order):
        _draw_world(ax, world, i, arena)
        ax.plot(t_pf[i, :, 0], t_pf[i, :, 1], color=PF_C, lw=1.8)
        ax.plot(t_ppo[i, :, 0], t_ppo[i, :, 1], color=PPO_C, lw=1.8)
        lab = {1: "reached", 2: "collided", 3: "timed out"}
        ax.set_title(f"PPO {lab[o_ppo[i]]} · PF {lab[o_pf[i]]}", fontsize=9)
    handles = [plt.Line2D([], [], color=PPO_C, lw=2, label="PPO (learned)"),
               plt.Line2D([], [], color=PF_C, lw=2, label="potential field")]
    fig.legend(handles=handles, loc="lower center", ncol=2, frameon=False)
    fig.tight_layout(rect=(0, 0.05, 1, 1), h_pad=1.6)
    fig.savefig(out / "trajectories_dense.png", dpi=140)
    plt.close(fig)


def animation(runs: Path, out: Path, n: int = 4, seed: int = 77, max_frames: int = 220) -> None:
    import imageio.v2 as imageio
    ppo = PPOController(sorted(runs.glob("ppo_seed*/policy.pt"))[0])
    env = NavEnv(n, seed=seed, n_obstacles=12)
    obs = env.reset()
    world = {"obs_c": env.obs_c.copy(), "obs_r": env.obs_r.copy(), "goal": env.goal.copy(), "start": env.pos.copy()}
    alive = np.ones(n, bool)
    trails = [[env.pos[i].copy()] for i in range(n)]
    status = [""] * n
    frames = []
    arena = env.cfg.arena
    for t in range(max_frames):
        fig, axes = plt.subplots(1, n, figsize=(3.0 * n, 3.5), dpi=80)
        for i, ax in enumerate(axes):
            _draw_world(ax, world, i, arena)
            tr = np.array(trails[i])
            ax.plot(tr[:, 0], tr[:, 1], color=PPO_C, lw=1.6)
            if alive[i]:
                p, th = env.pos[i], env.theta[i]
                for ang, r in zip(env.angles, env.last_ranges[i]):
                    e = p + r * np.array([np.cos(th + ang), np.sin(th + ang)])
                    ax.plot([p[0], e[0]], [p[1], e[1]], color="#f59f00", lw=0.6, alpha=0.55)
                ax.add_patch(Circle(p, env.cfg.robot_radius, color=PPO_C))
                ax.plot([p[0], p[0] + 0.35 * np.cos(th)], [p[1], p[1] + 0.35 * np.sin(th)], color="white", lw=1.5)
            ax.set_title(status[i] or f"t = {t * env.cfg.dt:4.1f} s", fontsize=10,
                         color="#1baf7a" if status[i].startswith("goal") else "#343a40")
        fig.tight_layout(pad=0.4)
        fig.canvas.draw()
        frames.append(np.asarray(fig.canvas.buffer_rgba())[..., :3].copy())
        plt.close(fig)
        if not alive.any():
            break
        act = ppo(env, obs)
        obs, _, done, info = env.step(act)
        for i in range(n):
            if alive[i]:
                trails[i].append(info["final_pos"][i].copy())
                if done[i]:
                    alive[i] = False
                    status[i] = "goal reached" if info["outcome"][i] == SUCCESS else "failed"
                    # keep the finished world on screen
                    env.obs_c[i], env.obs_r[i] = world["obs_c"][i], world["obs_r"][i]
    frames += [frames[-1]] * 15
    imageio.mimsave(out / "ppo_navigation.gif", frames[::2], duration=0.1, loop=0)


def main() -> None:
    p = argparse.ArgumentParser()
    p.add_argument("--runs", default="runs")
    p.add_argument("--results", default="results")
    p.add_argument("--out", default="assets")
    a = p.parse_args()
    runs, out = Path(a.runs), Path(a.out)
    out.mkdir(parents=True, exist_ok=True)
    res = json.loads((Path(a.results) / "evaluation.json").read_text())
    pf = PotentialField(**res["potential_field_params"])
    learning_curves(runs, out)
    trajectories(runs, pf, out)
    animation(runs, out)
    print("figures written to", out)


if __name__ == "__main__":
    main()
