
import sys
import time
import argparse
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import numpy as np
import pandas as pd
import torch
import torch.nn as nn

import config as C
from utils import set_seed, get_device
from rl_environment import ACTION_NAMES
from train_rl_agent import Policy, build_env


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--episodes", type=int, default=C.RL["n_episodes"])
    parser.add_argument("--seed", type=int, default=C.SEED + 1000)
    args = parser.parse_args()

    cfg = C.RL
    set_seed(args.seed)
    device = get_device()
    env = build_env(device, args.seed, arch="cnn")

    policy = Policy(
        env.observation_space.shape[0],
        env.action_space.n,
        cfg["hidden"],
    ).to(device)

    optimizer = torch.optim.Adam(
        policy.parameters(),
        lr=cfg["policy_lr"],
    )

    # A fresh baseline and policy; existing checkpoint remains untouched.
    baseline = np.zeros(cfg["episode_len"], dtype=np.float64)
    baseline_initialized = np.zeros(cfg["episode_len"], dtype=bool)
    log = []
    t0 = time.time()

    for ep in range(args.episodes):
        obs, info = env.reset(seed=args.seed + ep)
        log_probs, entropies, rewards, actions = [], [], [], []
        done = False

        while not done:
            obs_tensor = torch.as_tensor(
                obs, dtype=torch.float32, device=device
            )
            distribution = policy(obs_tensor)
            action = distribution.sample()

            obs, reward, done, _, info = env.step(action.item())

            log_probs.append(distribution.log_prob(action))
            entropies.append(distribution.entropy())
            rewards.append(float(reward))
            actions.append(info["action"])

        # Discounted return for each timestep.
        returns = []
        G = 0.0
        for reward in reversed(rewards):
            G = reward + cfg["gamma"] * G
            returns.append(G)
        returns = np.asarray(returns[::-1], dtype=np.float64)

        # Initialize each timestep baseline from earlier episodes only.
        advantages = np.zeros_like(returns)
        for t, value in enumerate(returns):
            if baseline_initialized[t]:
                advantages[t] = value - baseline[t]
            else:
                advantages[t] = value - returns.mean()

        # Normalize advantages for more stable policy-gradient updates.
        advantages = torch.as_tensor(
            advantages, dtype=torch.float32, device=device
        )
        if advantages.numel() > 1 and advantages.std(unbiased=False) > 1e-8:
            advantages = (
                advantages - advantages.mean()
            ) / (advantages.std(unbiased=False) + 1e-8)

        for t, value in enumerate(returns):
            if not baseline_initialized[t]:
                baseline[t] = value
                baseline_initialized[t] = True
            else:
                momentum = cfg["baseline_momentum"]
                baseline[t] = momentum * baseline[t] + (1 - momentum) * value

        log_prob_tensor = torch.stack(log_probs)
        entropy_tensor = torch.stack(entropies)

        loss = (
            -(log_prob_tensor * advantages.detach()).sum()
            - cfg["entropy_coef"] * entropy_tensor.sum()
        )

        optimizer.zero_grad()
        loss.backward()
        torch.nn.utils.clip_grad_norm_(policy.parameters(), max_norm=1.0)
        optimizer.step()

        log.append({
            "episode": ep + 1,
            "return": float(sum(rewards)),
            "start_macro_f1": float(
                env._evaluate()[1] if False else info.get("start_macro_f1", np.nan)
            ),
            "final_macro_f1": float(info["macro_f1"]),
            "actions": " ".join(actions),
            "loss": float(loss.detach().cpu()),
        })

        print(
            f"Episode {ep + 1:4d}/{args.episodes} | "
            f"return={sum(rewards):+.3f} | "
            f"final validation macro-F1={info['macro_f1']:.4f} | "
            f"actions={' '.join(actions)} | "
            f"{(time.time() - t0) / 60:.1f} min"
        )

    # Save to new filenames, never overwrite the original policy.
    output_dir = C.RESULTS_DIR / "development"
    output_dir.mkdir(parents=True, exist_ok=True)

    checkpoint_path = output_dir / "rl_policy_v2.pt"
    log_path = output_dir / "rl_train_log_v2.csv"

    torch.save({
        "policy": policy.cpu().state_dict(),
        "episode": args.episodes,
        "actions": ACTION_NAMES,
        "seed": args.seed,
        "baseline": baseline,
        "baseline_initialized": baseline_initialized,
    }, checkpoint_path)

    pd.DataFrame(log).to_csv(log_path, index=False)

    print(f"\nSaved new policy: {checkpoint_path}")
    print(f"Saved training log: {log_path}")
    print("Original RL checkpoint was not modified.")


if __name__ == "__main__":
    main()
