"""
Improved fidelity-aware RL curriculum training with REINFORCE.

Improvements:
- Computes advantages before updating the moving-average baseline.
- Normalizes advantages for more stable policy-gradient updates.
- Uses mean policy loss rather than summed policy loss.
- Clips gradients to limit excessively large updates.
- Maintains an entropy bonus to encourage exploration.
- Logs action diversity, policy entropy, reward and macro-F1.
- Saves to separate improved checkpoint and result files.

Run from the project root:
    python -u src/train_rl_agent_improved.py --fresh

Resume:
    python -u src/train_rl_agent_improved.py
"""

import sys
import time
import argparse
from pathlib import Path
from collections import Counter

# Make project-root modules importable when running from src/.
PROJECT_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(PROJECT_ROOT))

import numpy as np
import pandas as pd
import torch
import torch.nn as nn
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt

import config as C
from utils import (
    set_seed,
    get_device,
    load_data,
    load_tiered_pool,
    pool_by_class_tier,
)
from rl_environment import CurriculumEnv, ACTION_NAMES


class Policy(nn.Module):
    """Categorical policy mapping the RL state to action probabilities."""

    def __init__(self, obs_dim, n_actions, hidden):
        super().__init__()

        self.net = nn.Sequential(
            nn.Linear(obs_dim, hidden),
            nn.Tanh(),
            nn.Linear(hidden, hidden),
            nn.Tanh(),
            nn.Linear(hidden, n_actions),
        )

    def forward(self, obs):
        logits = self.net(obs)
        return torch.distributions.Categorical(logits=logits)


def build_env(device, seed, arch="cnn"):
    """Load project data, synthetic pool and baseline classifier."""

    data = load_data()
    pool_ct = pool_by_class_tier(load_tiered_pool())

    checkpoint_file = C.CKPT_DIR / f"clf_baseline_{arch}.pt"

    if not checkpoint_file.exists():
        raise FileNotFoundError(
            f"Baseline classifier checkpoint not found: "
            f"{checkpoint_file}"
        )

    base = torch.load(
        checkpoint_file,
        map_location=device,
        weights_only=False,
    )

    return CurriculumEnv(
        data,
        pool_ct,
        base,
        device,
        arch=arch,
        seed=seed,
    )


def main():
    parser = argparse.ArgumentParser(
        description="Train the improved ECG RL curriculum policy."
    )
    parser.add_argument(
        "--fresh",
        action="store_true",
        help="Start a fresh policy instead of resuming the improved run.",
    )
    args = parser.parse_args()

    cfg = C.RL

    # Reproducibility.
    set_seed(C.SEED)
    device = get_device()

    print("=" * 72, flush=True)
    print("IMPROVED ECG RL CURRICULUM TRAINING", flush=True)
    print(f"Project root: {PROJECT_ROOT}", flush=True)
    print(f"Device: {device}", flush=True)
    print(f"Target episodes: {cfg['n_episodes']}", flush=True)
    print(f"Episode length: {cfg['episode_len']}", flush=True)
    print(f"Actions: {len(ACTION_NAMES)}", flush=True)
    print("=" * 72, flush=True)

    # Build the environment and policy.
    env = build_env(device, C.SEED)

    obs_dim = env.observation_space.shape[0]
    n_actions = env.action_space.n

    if n_actions != len(ACTION_NAMES):
        raise ValueError(
            f"Environment has {n_actions} actions, but "
            f"ACTION_NAMES contains {len(ACTION_NAMES)}."
        )

    policy = Policy(
        obs_dim,
        n_actions,
        cfg["hidden"],
    )

    optimizer = torch.optim.Adam(
        policy.parameters(),
        lr=cfg["policy_lr"],
    )

    # Separate artifacts: do not overwrite existing policy checkpoints.
    checkpoint_path = C.CKPT_DIR / "rl_policy_improved.pt"
    log_path = C.RESULTS_DIR / "rl_train_log_improved.csv"
    figure_path = C.FIG_DIR / "fig_rl_learning_curve_improved.png"

    checkpoint_path.parent.mkdir(parents=True, exist_ok=True)
    log_path.parent.mkdir(parents=True, exist_ok=True)
    figure_path.parent.mkdir(parents=True, exist_ok=True)

    # Moving-average return baseline, one value per episode timestep.
    baseline = np.zeros(
        cfg["episode_len"],
        dtype=np.float32,
    )

    start_episode = 0
    log = []

    # Resume only the improved experiment, never the original policy.
    if checkpoint_path.exists() and not args.fresh:
        checkpoint = torch.load(
            checkpoint_path,
            map_location="cpu",
            weights_only=False,
        )

        policy.load_state_dict(checkpoint["policy"])
        optimizer.load_state_dict(checkpoint["opt"])

        baseline = np.asarray(
            checkpoint["baseline"],
            dtype=np.float32,
        )

        start_episode = int(checkpoint["episode"])

        if log_path.exists():
            log = pd.read_csv(log_path).to_dict("records")

        print(
            f"Resuming improved training from episode "
            f"{start_episode}.",
            flush=True,
        )

    elif args.fresh:
        print(
            "Starting a fresh improved policy. Existing policies "
            "will not be overwritten.",
            flush=True,
        )

        # Start a genuinely fresh improved run.
        baseline.fill(0.0)
        start_episode = 0
        log = []

    else:
        print(
            "No improved checkpoint found; starting from scratch.",
            flush=True,
        )

    def save_checkpoint(completed_episode):
        """Save the improved policy, optimizer and training log."""

        torch.save(
            {
                "policy": policy.state_dict(),
                "opt": optimizer.state_dict(),
                "baseline": baseline,
                "episode": completed_episode,
                "actions": ACTION_NAMES,
            },
            checkpoint_path,
        )

        pd.DataFrame(log).to_csv(
            log_path,
            index=False,
        )

        print(
            f"Saved improved checkpoint at episode "
            f"{completed_episode}.",
            flush=True,
        )

    start_time = time.time()

    for ep in range(start_episode, cfg["n_episodes"]):
        # Every episode begins from the environment's baseline classifier.
        obs, info = env.reset(seed=C.SEED + ep)

        starting_macro_f1 = float(info["macro_f1"])

        log_probs = []
        entropies = []
        rewards = []
        actions = []

        done = False
        truncated = False

        # Collect one curriculum episode.
        while not done and not truncated:
            # The policy remains on CPU, so observations are CPU tensors.
            obs_tensor = torch.as_tensor(
                np.asarray(obs, dtype=np.float32),
                dtype=torch.float32,
            )

            distribution = policy(obs_tensor)
            action = distribution.sample()

            log_probs.append(
                distribution.log_prob(action)
            )
            entropies.append(
                distribution.entropy()
            )

            obs, reward, done, truncated, info = env.step(
                int(action.item())
            )

            rewards.append(float(reward))
            actions.append(info["action"])

        if len(rewards) == 0:
            raise RuntimeError(
                f"Episode {ep + 1} ended without any rewards."
            )

        # Calculate discounted returns from the end of the episode.
        returns_list = []
        discounted_return = 0.0

        for reward in reversed(rewards):
            discounted_return = (
                reward + cfg["gamma"] * discounted_return
            )
            returns_list.append(discounted_return)

        returns = np.asarray(
            returns_list[::-1],
            dtype=np.float32,
        )

        n_steps = len(returns)

        if n_steps > len(baseline):
            raise RuntimeError(
                f"Episode has {n_steps} steps, but the baseline "
                f"only has {len(baseline)} entries."
            )

        # IMPORTANT FIX:
        # Calculate advantages using the OLD baseline first.
        # Do not initialize the baseline from this episode's returns,
        # because that would make the first episode's advantages zero.
        advantages = torch.as_tensor(
            returns - baseline[:n_steps],
            dtype=torch.float32,
        )

        # Update the moving-average baseline only after advantages
        # have been calculated.
        momentum = cfg["baseline_momentum"]

        baseline[:n_steps] = (
            momentum * baseline[:n_steps]
            + (1.0 - momentum) * returns
        )

        # Maintain exploration while gradually reducing the entropy bonus.
        progress = ep / max(
            1,
            cfg["n_episodes"] - 1,
        )

        entropy_coef = max(
            0.01,
            cfg["entropy_coef"] * (1.0 - 0.5 * progress),
        )

        # Normalize advantages to reduce variation in policy-gradient scale.
        if advantages.numel() > 1:
            advantages = (
                advantages - advantages.mean()
            ) / (
                advantages.std(unbiased=False) + 1e-8
            )

        stacked_log_probs = torch.stack(log_probs)
        stacked_entropies = torch.stack(entropies)

        # Mean rather than sum makes the loss scale less dependent
        # on the number of decisions in an episode.
        policy_loss = -(
            stacked_log_probs * advantages
        ).mean()

        entropy_bonus = stacked_entropies.mean()

        # Maximize expected return while retaining exploration.
        loss = policy_loss - entropy_coef * entropy_bonus

        optimizer.zero_grad()
        loss.backward()

        # Limit excessively large policy updates.
        torch.nn.utils.clip_grad_norm_(
            policy.parameters(),
            max_norm=1.0,
        )

        optimizer.step()

        # Episode diagnostics.
        action_counts = Counter(actions)

        most_used_action = (
            action_counts.most_common(1)[0][0]
            if action_counts
            else "none"
        )

        episode_return = float(sum(rewards))
        final_macro_f1 = float(info["macro_f1"])
        elapsed_minutes = (time.time() - start_time) / 60.0

        log.append(
            {
                "episode": ep + 1,
                "return": episode_return,
                "start_macro_f1": starting_macro_f1,
                "final_macro_f1": final_macro_f1,
                "actions": " ".join(actions),
                "unique_actions": len(action_counts),
                "most_used_action": most_used_action,
                "policy_entropy_mean": float(
                    entropy_bonus.detach().item()
                ),
                "entropy_coef": float(entropy_coef),
                "policy_loss": float(
                    policy_loss.detach().item()
                ),
            }
        )

        print(
            f"Episode {ep + 1:4d} | "
            f"Return {episode_return:+8.3f} | "
            f"Macro-F1 {starting_macro_f1:.4f} -> "
            f"{final_macro_f1:.4f} | "
            f"Unique actions {len(action_counts):2d} | "
            f"Entropy {entropy_bonus.item():.3f} | "
            f"Actions: {' '.join(actions)} | "
            f"{elapsed_minutes:.1f} min",
            flush=True,
        )

        # Save periodically and at the final episode.
        if (
            (ep + 1) % cfg["ckpt_every"] == 0
            or ep + 1 == cfg["n_episodes"]
        ):
            save_checkpoint(ep + 1)

    if not log:
        print(
            "No training episodes were run. Check n_episodes "
            "and the saved checkpoint episode.",
            flush=True,
        )
        return

    # Save the full log.
    df = pd.DataFrame(log)
    df.to_csv(log_path, index=False)

    # Plot the learning diagnostics.
    window = max(
        1,
        min(20, max(1, len(df) // 5)),
    )

    fig, axes = plt.subplots(
        1,
        3,
        figsize=(15, 4),
    )

    axes[0].plot(
        df["episode"],
        df["return"],
        alpha=0.3,
        label="Episode return",
    )
    axes[0].plot(
        df["episode"],
        df["return"].rolling(
            window,
            min_periods=1,
        ).mean(),
        label=f"Rolling mean ({window})",
    )
    axes[0].set_title("Episode return")
    axes[0].set_xlabel("Episode")
    axes[0].set_ylabel("Return")
    axes[0].legend()

    axes[1].plot(
        df["episode"],
        df["final_macro_f1"].rolling(
            window,
            min_periods=1,
        ).mean(),
        label="Final macro-F1",
    )
    axes[1].axhline(
        float(df["start_macro_f1"].iloc[0]),
        color="grey",
        linestyle="--",
        label="Starting classifier",
    )
    axes[1].set_title("Smoothed macro-F1")
    axes[1].set_xlabel("Episode")
    axes[1].set_ylabel("Macro-F1")
    axes[1].legend()

    axes[2].plot(
        df["episode"],
        df["policy_entropy_mean"],
        label="Policy entropy",
    )
    axes[2].plot(
        df["episode"],
        df["unique_actions"],
        label="Unique actions",
    )
    axes[2].set_title("Exploration diagnostics")
    axes[2].set_xlabel("Episode")
    axes[2].legend()

    fig.tight_layout()
    fig.savefig(
        figure_path,
        dpi=200,
    )
    plt.close(fig)

    print("\nIMPROVED RL TRAINING COMPLETE", flush=True)
    print(f"Checkpoint: {checkpoint_path}", flush=True)
    print(f"Training log: {log_path}", flush=True)
    print(f"Learning curves: {figure_path}", flush=True)
    print("Original RL checkpoints were not modified.", flush=True)


if __name__ == "__main__":
    main()