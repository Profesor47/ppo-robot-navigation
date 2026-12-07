import numpy as np
import pytest

from navrl.env import COLLISION, SUCCESS, NavEnv
from navrl.ppo import RunningMeanStd, compute_gae


def empty_world(n=1):
    env = NavEnv(n, seed=0, n_obstacles=2)
    env.reset()
    env.obs_c[:] = -100.0
    env.obs_r[:] = 0.0
    return env


def test_rays_hit_walls_in_empty_arena():
    env = empty_world()
    env.pos[0] = [2.0, 3.0]
    env.theta[0] = 0.0
    r = env.cast_rays()[0]
    k_fwd = np.argmin(np.abs(env.angles - 0.0))
    k_back = np.argmin(np.abs(np.abs(env.angles) - np.pi))
    assert r[k_fwd] == pytest.approx(env.cfg.beam_range)          # 6 m to the wall, clipped to 4 m
    assert r[k_back] == pytest.approx(2.0)                         # wall at x = 0


def test_ray_hits_circle_at_expected_distance():
    env = empty_world()
    env.pos[0] = [2.0, 4.0]
    env.theta[0] = 0.0
    env.obs_c[0, 0] = [4.0, 4.0]
    env.obs_r[0, 0] = 0.5
    r = env.cast_rays()[0]
    k_fwd = np.argmin(np.abs(env.angles))
    assert r[k_fwd] == pytest.approx(1.5)


def test_collision_and_success_are_detected():
    env = empty_world(2)
    env.pos[:] = [[1.0, 1.0], [4.0, 4.0]]
    env.theta[:] = 0.0
    env.obs_c[0, 0] = [1.65, 1.0]          # robot edge will touch it after one step
    env.obs_r[0, 0] = 0.4
    env.goal[1] = [4.1, 4.0]
    env.prev_dist[:] = np.linalg.norm(env.goal - env.pos, axis=1)
    _, rew, done, info = env.step(np.array([[1.0, 0.0], [1.0, 0.0]]))
    assert done.all()
    assert info["outcome"].tolist() == [COLLISION, SUCCESS]
    assert rew[1] > rew[0]


def test_reset_is_deterministic_for_a_seed():
    a, b = NavEnv(4, seed=7), NavEnv(4, seed=7)
    assert np.allclose(a.reset(), b.reset())
    assert np.allclose(a.obs_c, b.obs_c)


def test_gae_matches_reference_and_stops_at_episode_end():
    rew = np.array([[1.0], [1.0], [1.0]], np.float32)
    val = np.array([[0.5], [0.5], [0.5]], np.float32)
    next_val = np.array([[0.5], [2.0], [0.5]], np.float32)   # step 1 is a time-out with bootstrap 2.0
    terminal = np.zeros((3, 1), np.float32)
    ended = np.array([[0.0], [1.0], [0.0]], np.float32)
    g, lam = 0.9, 0.8
    adv, ret = compute_gae(rew, val, next_val, terminal, ended, g, lam)
    d2 = 1 + g * 0.5 - 0.5
    d1 = 1 + g * 2.0 - 0.5
    d0 = 1 + g * 0.5 - 0.5
    assert adv[2, 0] == pytest.approx(d2)
    assert adv[1, 0] == pytest.approx(d1)                     # no leakage from the next episode
    assert adv[0, 0] == pytest.approx(d0 + g * lam * d1)
    assert np.allclose(ret, adv + val)


def test_running_mean_std_matches_numpy():
    x = np.random.default_rng(0).normal(3.0, 2.0, size=(5000, 3))
    rms = RunningMeanStd(3)
    for chunk in np.array_split(x, 7):
        rms.update(chunk)
    assert np.allclose(rms.mean, x.mean(0), atol=1e-3)
    assert np.allclose(rms.var, x.var(0), atol=1e-2)
