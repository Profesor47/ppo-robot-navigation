"""Vectorised 2D navigation environment for a differential-drive robot.

Each of ``num_envs`` worlds is a square arena with circular obstacles. The
robot senses its surroundings with a ring of range beams (a simple 2D lidar)
and must reach a goal without touching an obstacle or a wall. Everything is
computed with NumPy over all worlds at once, so thousands of steps per second
are possible on one CPU core.

Observation (29 values, all roughly in [-1, 1]):
    24 normalised beam ranges, distance to goal / arena size,
    cos and sin of the goal bearing in the robot frame,
    current linear and angular velocity (normalised).
Action (2 values in [-1, 1]):
    a[0] -> forward speed in [0, v_max], a[1] -> turn rate in [-w_max, w_max].
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np


@dataclass
class EnvConfig:
    arena: float = 8.0           # metres
    robot_radius: float = 0.20
    n_beams: int = 24
    beam_range: float = 4.0
    max_obstacles: int = 14
    min_obstacles: int = 2
    obstacle_radius: tuple[float, float] = (0.3, 0.8)
    goal_radius: float = 0.35
    min_start_goal: float = 3.0
    v_max: float = 1.0           # m/s
    w_max: float = 2.0           # rad/s
    dt: float = 0.1              # s
    max_steps: int = 300
    # reward shaping
    progress_scale: float = 2.0
    step_penalty: float = 0.005
    near_penalty: float = 0.05
    success_reward: float = 10.0
    collision_penalty: float = 10.0


OBS_DIM = 29
ACT_DIM = 2

SUCCESS, COLLISION, TIMEOUT = 1, 2, 3


class NavEnv:
    def __init__(self, num_envs: int = 32, cfg: EnvConfig | None = None, seed: int = 0,
                 n_obstacles: int | tuple[int, int] | None = None):
        self.cfg = cfg or EnvConfig()
        self.n = num_envs
        self.rng = np.random.default_rng(seed)
        if n_obstacles is None:
            n_obstacles = (self.cfg.min_obstacles, self.cfg.max_obstacles)
        if isinstance(n_obstacles, int):
            n_obstacles = (n_obstacles, n_obstacles)
        self.n_obs_range = n_obstacles
        c = self.cfg
        self.angles = np.linspace(-np.pi, np.pi, c.n_beams, endpoint=False)
        M = c.max_obstacles
        self.obs_c = np.zeros((self.n, M, 2))
        self.obs_r = np.zeros((self.n, M))
        self.pos = np.zeros((self.n, 2))
        self.theta = np.zeros(self.n)
        self.vel = np.zeros((self.n, 2))      # (v, w)
        self.goal = np.zeros((self.n, 2))
        self.steps = np.zeros(self.n, dtype=np.int64)
        self.prev_dist = np.zeros(self.n)
        self.last_ranges = np.zeros((self.n, c.n_beams))

    # ------------------------------------------------------------------ worlds
    def _new_world(self, i: int) -> None:
        c, rng = self.cfg, self.rng
        M = c.max_obstacles
        k = rng.integers(self.n_obs_range[0], self.n_obs_range[1] + 1)
        self.obs_c[i] = -100.0
        self.obs_r[i] = 0.0
        margin = 0.6
        placed = 0
        while placed < k:
            r = rng.uniform(*c.obstacle_radius)
            p = rng.uniform(r, c.arena - r, size=2)
            d = np.linalg.norm(self.obs_c[i, :placed] - p, axis=1) - self.obs_r[i, :placed] - r
            if placed == 0 or d.min() > 0.4:
                self.obs_c[i, placed] = p
                self.obs_r[i, placed] = r
                placed += 1
        assert placed <= M

        def free_point() -> np.ndarray:
            for _ in range(1000):
                p = rng.uniform(margin, c.arena - margin, size=2)
                clear = np.linalg.norm(self.obs_c[i] - p, axis=1) - self.obs_r[i]
                if clear.min() > margin:
                    return p
            raise RuntimeError("could not place a free point")

        for _ in range(1000):
            s, g = free_point(), free_point()
            if np.linalg.norm(s - g) >= c.min_start_goal:
                break
        self.pos[i], self.goal[i] = s, g
        self.theta[i] = rng.uniform(-np.pi, np.pi)
        self.vel[i] = 0.0
        self.steps[i] = 0
        self.prev_dist[i] = np.linalg.norm(g - s)

    def reset(self) -> np.ndarray:
        for i in range(self.n):
            self._new_world(i)
        return self._observe()

    # ----------------------------------------------------------------- sensing
    def cast_rays(self, pos: np.ndarray | None = None, theta: np.ndarray | None = None) -> np.ndarray:
        """Distance along each beam to the first obstacle or wall, clipped to beam_range."""
        c = self.cfg
        pos = self.pos if pos is None else pos
        theta = self.theta if theta is None else theta
        ang = theta[:, None] + self.angles[None, :]                     # N,B
        d = np.stack([np.cos(ang), np.sin(ang)], axis=-1)               # N,B,2
        # circles: |p + t d - c|^2 = R^2
        oc = pos[:, None, :] - self.obs_c                                # N,M,2
        b = np.einsum("nbk,nmk->nbm", d, oc)                             # N,B,M
        cc = (oc ** 2).sum(-1) - self.obs_r ** 2                         # N,M
        disc = b ** 2 - cc[:, None, :]
        t = -b - np.sqrt(np.maximum(disc, 0.0))
        t = np.where((disc > 0) & (t > 0) & (self.obs_r[:, None, :] > 0), t, np.inf)
        t_obs = t.min(-1)
        # walls
        with np.errstate(divide="ignore", invalid="ignore"):
            tx = np.where(d[..., 0] > 0, (c.arena - pos[:, None, 0]) / d[..., 0],
                          np.where(d[..., 0] < 0, -pos[:, None, 0] / d[..., 0], np.inf))
            ty = np.where(d[..., 1] > 0, (c.arena - pos[:, None, 1]) / d[..., 1],
                          np.where(d[..., 1] < 0, -pos[:, None, 1] / d[..., 1], np.inf))
        return np.minimum(np.minimum(t_obs, np.minimum(tx, ty)), c.beam_range)

    def clearance(self) -> np.ndarray:
        """Distance from the robot's edge to the nearest obstacle or wall."""
        c = self.cfg
        d_obs = (np.linalg.norm(self.obs_c - self.pos[:, None, :], axis=-1) - self.obs_r).min(-1)
        d_wall = np.minimum(self.pos, c.arena - self.pos).min(-1)
        return np.minimum(d_obs, d_wall) - c.robot_radius

    def _goal_polar(self) -> tuple[np.ndarray, np.ndarray]:
        delta = self.goal - self.pos
        dist = np.linalg.norm(delta, axis=1)
        bearing = np.arctan2(delta[:, 1], delta[:, 0]) - self.theta
        return dist, np.arctan2(np.sin(bearing), np.cos(bearing))

    def _observe(self) -> np.ndarray:
        c = self.cfg
        self.last_ranges = self.cast_rays()
        dist, bearing = self._goal_polar()
        return np.concatenate([
            self.last_ranges / c.beam_range * 2 - 1,
            (dist / c.arena)[:, None],
            np.cos(bearing)[:, None], np.sin(bearing)[:, None],
            (self.vel[:, :1] / c.v_max) * 2 - 1,
            self.vel[:, 1:] / c.w_max,
        ], axis=1).astype(np.float32)

    # ---------------------------------------------------------------- dynamics
    def step(self, action: np.ndarray):
        """Advance all worlds. Finished worlds are reset automatically.

        Returns obs, reward, done, info where info["outcome"] holds 0 (running),
        SUCCESS, COLLISION or TIMEOUT, and info["final_obs"] the observation
        before the automatic reset (needed to bootstrap time-outs).
        """
        c = self.cfg
        a = np.clip(action, -1.0, 1.0)
        v = (a[:, 0] + 1) * 0.5 * c.v_max
        w = a[:, 1] * c.w_max
        self.vel[:, 0], self.vel[:, 1] = v, w
        self.theta = np.arctan2(np.sin(self.theta + w * c.dt), np.cos(self.theta + w * c.dt))
        self.pos = self.pos + np.stack([np.cos(self.theta), np.sin(self.theta)], 1) * v[:, None] * c.dt
        self.steps += 1

        dist, _ = self._goal_polar()
        clear = self.clearance()
        reward = c.progress_scale * (self.prev_dist - dist) - c.step_penalty
        reward -= c.near_penalty * np.clip((0.3 - clear) / 0.3, 0, 1)
        self.prev_dist = dist

        outcome = np.zeros(self.n, dtype=np.int64)
        outcome[self.steps >= c.max_steps] = TIMEOUT
        outcome[clear <= 0] = COLLISION
        outcome[dist <= c.goal_radius] = SUCCESS
        reward = reward + np.where(outcome == SUCCESS, c.success_reward, 0.0)
        reward = reward - np.where(outcome == COLLISION, c.collision_penalty, 0.0)
        done = outcome > 0

        obs = self._observe()
        final_obs, final_pos = obs.copy(), self.pos.copy()
        for i in np.flatnonzero(done):
            self._new_world(i)
        if done.any():
            obs = self._observe()
        return obs, reward.astype(np.float32), done, {"outcome": outcome, "final_obs": final_obs,
                                                      "final_pos": final_pos}
