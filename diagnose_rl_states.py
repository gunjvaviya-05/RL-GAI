
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent
sys.path.insert(0, str(ROOT / "src"))
sys.path.insert(0, str(ROOT))

import csv
import torch
import numpy as np

import config as C
from train_rl_agent import Policy, build_env
from rl_environment import ACTION_NAMES
from utils import get_device

device = get_device()

# Load the existing environment and trained policy.
env = build_env(device, C.SEED, arch="cnn")

checkpoint = torch.load(
    C.CKPT_DIR / "rl_policy.pt",
    map_location="cpu",
    weights_only=False
)

policy = Policy(
    env.observation_space.shape[0],
    env.action_space.n,
    C.RL["hidden"]
)
policy.load_state_dict(checkpoint["policy"])
policy.eval()

# Reproduce the first evaluation seed.
obs, info = env.reset(seed=10000)

output_path = ROOT / "results" / "rl_state_diagnostic.csv"
output_path.parent.mkdir(parents=True, exist_ok=True)

rows = []

print("Initial validation macro-F1:", round(info["macro_f1"], 6))
print("\nState-by-state action probabilities\n")

for round_idx in range(C.RL["episode_len"]):
    with torch.no_grad():
        dist = policy(torch.as_tensor(obs, dtype=torch.float32))
        probs = dist.probs.cpu().numpy()

    greedy_idx = int(np.argmax(probs))
    greedy_action = ACTION_NAMES[greedy_idx]

    row = {
        "round": round_idx + 1,
        "validation_macro_f1": float(info["macro_f1"]),
        "elapsed_fraction": float(obs[-1]),
        "greedy_action": greedy_action,
        "greedy_probability": float(probs[greedy_idx]),
    }

    for action, prob in zip(ACTION_NAMES, probs):
        row[f"p_{action}"] = float(prob)

    rows.append(row)

    top_idx = np.argsort(probs)[::-1][:4]
    top_text = ", ".join(
        f"{ACTION_NAMES[i]}={probs[i]:.3f}" for i in top_idx
    )

    print(
        f"Round {round_idx + 1:02d} | "
        f"val F1={info['macro_f1']:.4f} | "
        f"elapsed={obs[-1]:.2f} | "
        f"greedy={greedy_action} "
        f"({probs[greedy_idx]:.3f}) | "
        f"top: {top_text}"
    )

    # Execute the greedy action to observe the next state.
    # This changes only the in-memory diagnostic environment.
    mix = env.pool  # not used directly; action is selected below
    action_mix = None

    from rl_environment import ACTIONS
    action_name, action_mix = ACTIONS[greedy_idx]

    obs, reward, terminated, truncated, info = env.step_mix(
        action_mix, action_name
    )

    if terminated or truncated:
        break

with output_path.open("w", newline="", encoding="utf-8") as f:
    writer = csv.DictWriter(f, fieldnames=rows[0].keys())
    writer.writeheader()
    writer.writerows(rows)

greedy_actions = [r["greedy_action"] for r in rows]

print("\nSummary")
print("Rounds inspected:", len(rows))
print("Greedy action counts:")
for action in ACTION_NAMES:
    count = greedy_actions.count(action)
    if count:
        print(f"  {action}: {count}")

print("\nSaved diagnostic:", output_path)
