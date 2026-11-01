"""
STAGE 5 - Train the fidelity-aware RL curriculum controller with REINFORCE (Williams, 1992).
Always trained with the CNN classifier (fast); run_curricula.py later tests it on the Transformer.

  * Policy: small MLP, state (6) -> softmax over the 13 (class, fidelity-tier) actions.
  * Variance reduction: a per-timestep moving-average baseline b_t, advantage A_t = G_t - b_t.
  * Exploration: entropy bonus.
  * Checkpoints every RL['ckpt_every'] episodes (resumes automatically).

    python src/train_rl_agent.py            # resume if checkpoint exists
    python src/train_rl_agent.py --fresh
"""
import sys, time, argparse
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import numpy as np
import pandas as pd
import torch
import torch.nn as nn
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

import config as C
from utils import set_seed, get_device, load_data, load_tiered_pool, pool_by_class_tier
from rl_environment import CurriculumEnv, ACTION_NAMES


class Policy(nn.Module):
    def __init__(self, obs_dim, n_actions, hidden):
        super().__init__()
        self.net = nn.Sequential(nn.Linear(obs_dim, hidden), nn.Tanh(),
                                 nn.Linear(hidden, hidden), nn.Tanh(),
                                 nn.Linear(hidden, n_actions))

    def forward(self, obs):
        return torch.distributions.Categorical(logits=self.net(obs))


def build_env(device, seed, arch="cnn"):
    d = load_data()
    pool_ct = pool_by_class_tier(load_tiered_pool())
    base = torch.load(C.CKPT_DIR / f"clf_baseline_{arch}.pt", map_location=device)
    return CurriculumEnv(d, pool_ct, base, device, arch=arch, seed=seed)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--fresh", action="store_true")
    args = ap.parse_args()
    cfg = C.RL
    set_seed(C.SEED)
    device = get_device()
    env = build_env(device, C.SEED)
    policy = Policy(env.observation_space.shape[0], env.action_space.n, cfg["hidden"])
    opt = torch.optim.Adam(policy.parameters(), lr=cfg["policy_lr"])
    baseline = np.zeros(cfg["episode_len"])
    start, log = 0, []

    ckpt = C.CKPT_DIR / "rl_policy.pt"
    log_path = C.RESULTS_DIR / "rl_train_log.csv"
    if ckpt.exists() and not args.fresh:
        ck = torch.load(ckpt, map_location="cpu", weights_only=False)
        policy.load_state_dict(ck["policy"]); opt.load_state_dict(ck["opt"])
        baseline, start = ck["baseline"], ck["episode"]
        if log_path.exists():
            log = pd.read_csv(log_path).to_dict("records")
        print(f"resumed from episode {start}")

    def save(ep):
        torch.save({"policy": policy.state_dict(), "opt": opt.state_dict(), "baseline": baseline,
                    "episode": ep, "actions": ACTION_NAMES}, ckpt)
        pd.DataFrame(log).to_csv(log_path, index=False)

    t0 = time.time()
    for ep in range(start, cfg["n_episodes"]):
        obs, info = env.reset(seed=C.SEED + ep)
        start_f1 = info["macro_f1"]
        logps, ents, rews, acts = [], [], [], []
        done = False
        while not done:
            dist = policy(torch.as_tensor(obs))
            a = dist.sample()
            obs, r, done, _, info = env.step(a.item())
            logps.append(dist.log_prob(a)); ents.append(dist.entropy()); rews.append(r); acts.append(info["action"])

        G, returns = 0.0, []
        for r in reversed(rews):
            G = r + cfg["gamma"] * G
            returns.append(G)
        returns = np.array(returns[::-1])
        if ep == 0:
            baseline = returns.copy()
        adv = torch.as_tensor(returns - baseline, dtype=torch.float32)
        baseline = cfg["baseline_momentum"] * baseline + (1 - cfg["baseline_momentum"]) * returns

        loss = -(torch.stack(logps) * adv).sum() - cfg["entropy_coef"] * torch.stack(ents).sum()
        opt.zero_grad(); loss.backward(); opt.step()

        log.append({"episode": ep + 1, "return": float(sum(rews)), "start_macro_f1": start_f1,
                    "final_macro_f1": info["macro_f1"], "actions": " ".join(acts)})
        print(f"ep {ep + 1:4d}  return {sum(rews):+7.3f}  macro-F1 {start_f1:.4f} -> {info['macro_f1']:.4f}  "
              f"actions: {' '.join(acts)}  ({(time.time() - t0) / 60:.1f} min)")
        if (ep + 1) % cfg["ckpt_every"] == 0 or ep + 1 == cfg["n_episodes"]:
            save(ep + 1)

    df = pd.DataFrame(log)
    win = max(1, min(20, len(df) // 5))
    fig, axes = plt.subplots(1, 2, figsize=(11, 3.5))
    axes[0].plot(df["episode"], df["return"], alpha=0.3, label="episode")
    axes[0].plot(df["episode"], df["return"].rolling(win, min_periods=1).mean(), label=f"moving avg ({win})")
    axes[0].set_xlabel("episode"); axes[0].set_ylabel("return"); axes[0].set_title("RL learning curve"); axes[0].legend()
    axes[1].plot(df["episode"], df["final_macro_f1"].rolling(win, min_periods=1).mean())
    axes[1].axhline(df["start_macro_f1"].iloc[0], color="grey", ls="--", label="baseline classifier")
    axes[1].set_xlabel("episode"); axes[1].set_ylabel("val macro-F1 at episode end"); axes[1].legend()
    fig.tight_layout(); fig.savefig(C.FIG_DIR / "fig_rl_learning_curve.png", dpi=200); plt.close(fig)
    print("saved checkpoints/rl_policy.pt, results/rl_train_log.csv, fig_rl_learning_curve.png")


if __name__ == "__main__":
    main()