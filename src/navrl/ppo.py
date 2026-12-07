"""Proximal Policy Optimization (clipped objective), written from scratch.

    python -m navrl.ppo --steps 5000000 --out runs/ppo

Components: Gaussian actor with state-independent log-std, separate critic,
generalised advantage estimation, running observation normalisation,
time-out bootstrapping, clipped value loss and a linear learning-rate decay.
"""

from __future__ import annotations

import argparse
import json
import time
from dataclasses import asdict, dataclass
from pathlib import Path

import numpy as np
import torch
import torch.nn as nn

from .env import ACT_DIM, OBS_DIM, SUCCESS, COLLISION, TIMEOUT, NavEnv


@dataclass
class PPOConfig:
    num_envs: int = 32
    rollout: int = 256            # steps per env per update
    gamma: float = 0.99
    lam: float = 0.95
    clip: float = 0.2
    epochs: int = 10
    minibatch: int = 2048
    lr: float = 3e-4
    ent_coef: float = 0.0
    vf_coef: float = 0.5
    max_grad_norm: float = 0.5
    hidden: int = 128
    total_steps: int = 5_000_000
    seed: int = 0


class RunningMeanStd:
    def __init__(self, shape):
        self.mean = np.zeros(shape, np.float64)
        self.var = np.ones(shape, np.float64)
        self.count = 1e-4

    def update(self, x: np.ndarray) -> None:
        bm, bv, bc = x.mean(0), x.var(0), x.shape[0]
        delta = bm - self.mean
        tot = self.count + bc
        self.mean = self.mean + delta * bc / tot
        self.var = (self.var * self.count + bv * bc + delta ** 2 * self.count * bc / tot) / tot
        self.count = tot

    def normalize(self, x: np.ndarray) -> np.ndarray:
        return np.clip((x - self.mean) / np.sqrt(self.var + 1e-8), -10, 10).astype(np.float32)

    def state_dict(self) -> dict:
        return {"mean": self.mean.tolist(), "var": self.var.tolist(), "count": self.count}

    def load_state_dict(self, d: dict) -> None:
        self.mean, self.var, self.count = np.array(d["mean"]), np.array(d["var"]), d["count"]


def mlp(i: int, h: int, o: int, out_gain: float) -> nn.Sequential:
    net = nn.Sequential(nn.Linear(i, h), nn.Tanh(), nn.Linear(h, h), nn.Tanh(), nn.Linear(h, o))
    for m in net:
        if isinstance(m, nn.Linear):
            nn.init.orthogonal_(m.weight, np.sqrt(2))
            nn.init.zeros_(m.bias)
    nn.init.orthogonal_(net[-1].weight, out_gain)
    return net


class ActorCritic(nn.Module):
    def __init__(self, hidden: int = 128):
        super().__init__()
        self.actor = mlp(OBS_DIM, hidden, ACT_DIM, 0.01)
        self.critic = mlp(OBS_DIM, hidden, 1, 1.0)
        self.log_std = nn.Parameter(torch.full((ACT_DIM,), -0.5))

    def dist(self, obs: torch.Tensor) -> torch.distributions.Normal:
        return torch.distributions.Normal(self.actor(obs), self.log_std.exp())

    def value(self, obs: torch.Tensor) -> torch.Tensor:
        return self.critic(obs).squeeze(-1)

    @torch.no_grad()
    def act(self, obs: np.ndarray, deterministic: bool = False) -> np.ndarray:
        o = torch.as_tensor(obs)
        a = self.actor(o) if deterministic else self.dist(o).sample()
        return a.numpy()


def compute_gae(rew, val, next_val, terminal, ended, gamma, lam):
    """GAE over a [T, N] rollout.

    ``next_val[t]`` is the value of the state reached at step t (for a
    time-out, the state before the automatic reset). ``terminal`` marks
    success or collision, where the future value is zero; ``ended`` marks any
    episode end, where the advantage recursion must stop.
    """
    T = rew.shape[0]
    adv = np.zeros_like(rew)
    last = np.zeros(rew.shape[1], dtype=rew.dtype)
    for t in reversed(range(T)):
        delta = rew[t] + gamma * next_val[t] * (1.0 - terminal[t]) - val[t]
        last = delta + gamma * lam * (1.0 - ended[t]) * last
        adv[t] = last
    return adv, adv + val


def train(cfg: PPOConfig, out: Path, log_every: int = 1) -> None:
    out.mkdir(parents=True, exist_ok=True)
    torch.manual_seed(cfg.seed)
    np.random.seed(cfg.seed)
    env = NavEnv(cfg.num_envs, seed=cfg.seed)
    model = ActorCritic(cfg.hidden)
    opt = torch.optim.Adam(model.parameters(), lr=cfg.lr, eps=1e-5)
    rms = RunningMeanStd(OBS_DIM)

    T, N = cfg.rollout, cfg.num_envs
    n_updates = cfg.total_steps // (T * N)
    raw = env.reset()
    rms.update(raw)
    history, ep_outcomes, ep_returns = [], [], []
    ret_acc = np.zeros(N)
    t_start = time.time()

    for update in range(1, n_updates + 1):
        frac = 1.0 - (update - 1) / n_updates
        for g in opt.param_groups:
            g["lr"] = cfg.lr * frac

        b_obs = np.zeros((T, N, OBS_DIM), np.float32)
        b_act = np.zeros((T, N, ACT_DIM), np.float32)
        b_logp = np.zeros((T, N), np.float32)
        b_rew = np.zeros((T, N), np.float32)
        b_term = np.zeros((T, N), np.float32)
        b_end = np.zeros((T, N), np.float32)
        b_val = np.zeros((T, N), np.float32)
        b_next_val = np.zeros((T, N), np.float32)

        obs = rms.normalize(raw)
        for t in range(T):
            with torch.no_grad():
                o = torch.as_tensor(obs)
                d = model.dist(o)
                a = d.sample()
                b_logp[t] = d.log_prob(a).sum(-1).numpy()
                b_val[t] = model.value(o).numpy()
            b_obs[t], b_act[t] = obs, a.numpy()
            raw, rew, done, info = env.step(a.numpy())
            rms.update(raw)
            b_rew[t] = rew
            outcome = info["outcome"]
            # terminal = success/collision; time-outs are bootstrapped from final_obs
            b_term[t] = np.isin(outcome, (SUCCESS, COLLISION)).astype(np.float32)
            b_end[t] = done.astype(np.float32)
            obs = rms.normalize(raw)
            with torch.no_grad():
                nv = model.value(torch.as_tensor(obs)).numpy()
                if (outcome == TIMEOUT).any():
                    fv = model.value(torch.as_tensor(rms.normalize(info["final_obs"]))).numpy()
                    nv = np.where(outcome == TIMEOUT, fv, nv)
            b_next_val[t] = nv
            ret_acc += rew
            for i in np.flatnonzero(done):
                ep_outcomes.append(int(outcome[i]))
                ep_returns.append(float(ret_acc[i]))
                ret_acc[i] = 0.0

        adv, ret = compute_gae(b_rew, b_val, b_next_val, b_term, b_end, cfg.gamma, cfg.lam)
        f_obs = torch.as_tensor(b_obs.reshape(-1, OBS_DIM))
        f_act = torch.as_tensor(b_act.reshape(-1, ACT_DIM))
        f_logp = torch.as_tensor(b_logp.reshape(-1))
        f_adv = torch.as_tensor(adv.reshape(-1))
        f_ret = torch.as_tensor(ret.reshape(-1))
        f_val = torch.as_tensor(b_val.reshape(-1))

        clipfracs, approx_kl = [], 0.0
        for _ in range(cfg.epochs):
            perm = torch.randperm(T * N)
            for s in range(0, T * N, cfg.minibatch):
                idx = perm[s:s + cfg.minibatch]
                d = model.dist(f_obs[idx])
                logp = d.log_prob(f_act[idx]).sum(-1)
                ratio = (logp - f_logp[idx]).exp()
                a_ = f_adv[idx]
                a_ = (a_ - a_.mean()) / (a_.std() + 1e-8)
                pg = torch.max(-a_ * ratio, -a_ * ratio.clamp(1 - cfg.clip, 1 + cfg.clip)).mean()
                v = model.value(f_obs[idx])
                v_clip = f_val[idx] + (v - f_val[idx]).clamp(-cfg.clip, cfg.clip)
                vl = 0.5 * torch.max((v - f_ret[idx]) ** 2, (v_clip - f_ret[idx]) ** 2).mean()
                ent = d.entropy().sum(-1).mean()
                loss = pg + cfg.vf_coef * vl - cfg.ent_coef * ent
                opt.zero_grad()
                loss.backward()
                nn.utils.clip_grad_norm_(model.parameters(), cfg.max_grad_norm)
                opt.step()
                with torch.no_grad():
                    approx_kl = ((ratio - 1) - (logp - f_logp[idx])).mean().item()
                    clipfracs.append(((ratio - 1).abs() > cfg.clip).float().mean().item())

        steps = update * T * N
        recent = ep_outcomes[-300:]
        rec = {
            "update": update, "steps": steps, "episodes": len(ep_outcomes),
            "success": float(np.mean([o == SUCCESS for o in recent])) if recent else 0.0,
            "collision": float(np.mean([o == COLLISION for o in recent])) if recent else 0.0,
            "timeout": float(np.mean([o == TIMEOUT for o in recent])) if recent else 0.0,
            "return": float(np.mean(ep_returns[-300:])) if ep_returns else 0.0,
            "approx_kl": approx_kl, "clipfrac": float(np.mean(clipfracs)),
            "std": model.log_std.exp().mean().item(), "sps": steps / (time.time() - t_start),
        }
        history.append(rec)
        if update % log_every == 0 or update == n_updates:
            print(f"[{update:4d}/{n_updates}] steps {steps/1e6:5.2f}M  success {rec['success']:.2f}  "
                  f"collision {rec['collision']:.2f}  timeout {rec['timeout']:.2f}  return {rec['return']:6.2f}  "
                  f"std {rec['std']:.2f}  {rec['sps']:.0f} sps", flush=True)
        if update % 25 == 0 or update == n_updates:
            save(model, rms, cfg, out)
            (out / "history.json").write_text(json.dumps(history))
    print(f"finished in {(time.time() - t_start)/60:.1f} min")


def save(model: ActorCritic, rms: RunningMeanStd, cfg: PPOConfig, out: Path) -> None:
    torch.save({"model": model.state_dict(), "rms": rms.state_dict(), "cfg": asdict(cfg)}, out / "policy.pt")


def load(path: Path) -> tuple[ActorCritic, RunningMeanStd]:
    ck = torch.load(path, map_location="cpu", weights_only=False)
    model = ActorCritic(ck["cfg"]["hidden"])
    model.load_state_dict(ck["model"])
    rms = RunningMeanStd(OBS_DIM)
    rms.load_state_dict(ck["rms"])
    return model.eval(), rms


def main() -> None:
    p = argparse.ArgumentParser()
    p.add_argument("--steps", type=int, default=PPOConfig.total_steps)
    p.add_argument("--seed", type=int, default=0)
    p.add_argument("--out", default="runs/ppo")
    p.add_argument("--threads", type=int, default=2)
    a = p.parse_args()
    torch.set_num_threads(a.threads)
    train(PPOConfig(total_steps=a.steps, seed=a.seed), Path(a.out))


if __name__ == "__main__":
    main()
