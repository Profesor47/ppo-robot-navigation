"""Non-learned controllers that use exactly the same observations as the policy."""

from __future__ import annotations

import numpy as np

from .env import NavEnv


class RandomController:
    name = "random"

    def __init__(self, seed: int = 0):
        self.rng = np.random.default_rng(seed)

    def __call__(self, env: NavEnv, obs: np.ndarray) -> np.ndarray:
        return self.rng.uniform(-1, 1, size=(env.n, 2))


class PotentialField:
    """Classic artificial potential field (Khatib, 1986) on range-sensor readings.

    The goal attracts with a unit vector; every beam closer than ``d0`` repels
    with magnitude k_rep * (1/r - 1/d0) / r^2. The robot turns towards the
    resulting force and slows down when it points away from it or when the
    space in front is tight.
    """

    name = "potential field"

    def __init__(self, k_rep: float = 0.5, d0: float = 1.2, k_w: float = 1.5):
        self.k_rep, self.d0, self.k_w = k_rep, d0, k_w

    def __call__(self, env: NavEnv, obs: np.ndarray) -> np.ndarray:
        c = env.cfg
        r = np.maximum(env.last_ranges - c.robot_radius, 0.05)           # N,B surface distance
        dist, bearing = env._goal_polar()
        fx, fy = np.cos(bearing), np.sin(bearing)
        mag = np.where(r < self.d0, self.k_rep * (1 / r - 1 / self.d0) / r ** 2, 0.0)
        fx = fx - (mag * np.cos(env.angles)).sum(1)
        fy = fy - (mag * np.sin(env.angles)).sum(1)
        heading = np.arctan2(fy, fx)
        front = np.abs(env.angles) <= np.pi / 6
        front_clear = r[:, front].min(1)
        speed = np.clip(np.cos(heading), 0, 1) * np.clip((front_clear - 0.1) / 0.8, 0.0, 1.0)
        speed = np.minimum(speed, np.clip(dist / 1.0, 0.3, 1.0))
        a0 = speed * 2 - 1
        a1 = np.clip(self.k_w * heading / c.w_max * 2, -1, 1)
        return np.stack([a0, a1], 1)
