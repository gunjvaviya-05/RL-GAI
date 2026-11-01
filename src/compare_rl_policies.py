
import sys
from pathlib import Path
from collections import Counter

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import numpy as np
import torch
import config as C
from utils import set_seed, load_data
from classifier_model import predict, compute_metrics
from rl_environment import ACTIONS, fixed_mix
from train_rl_agent import Policy, build_env


def load_policy(path, env):
    checkpoint = torch.load(
        path, map_location="cpu", weights_only=False
    )
    policy = Policy(
        env.observation_space.shape[0],
        env.action_space.n,
        C.RL["hidden"],
    )
    policy.load_state_dict(checkpoint["policy"])
    policy.eval()
    return policy


def main():
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    data = load_data()
    env = build_env(device, C.SEED, arch="cnn")

    old_path = C.CKPT_DIR / "rl_policy.pt"
    new_path = C.RESULTS_DIR / "development" / "rl_policy_v2.pt"

    old_policy = load_policy(old_path, env)
    new_policy = load_policy(new_path, env)

    policies = {
        "old_rl": old_policy,
        "new_rl_v2": new_policy,
    }

    seeds = list(C.EVAL_SEEDS[:3])
    results = []

    for seed in seeds:
        for method, policy in policies.items():
            set_seed(seed)
            obs, info = env.reset(seed=10_000 + seed)
            actions = []
            done = False

            while not done:
                with torch.no_grad():
                    obs_tensor = torch.as_tensor(
                        obs, dtype=torch.float32
                    )
                    action_id = int(policy(obs_tensor).probs.argmax().item())

                action_name, mix = ACTIONS[action_id]
                actions.append(action_name)
                obs, _, done, _, info = env.step_mix(mix, action_name)

            metrics = compute_metrics(
                data["y_val"],
                predict(env.model, data["X_val"], device),
            )
            results.append({
                "seed": int(seed),
                "method": method,
                "macro_f1": float(metrics["macro_f1"]),
                "accuracy": float(metrics["accuracy"]),
                "per_class": metrics["per_class"],
                "actions": actions,
                "action_counts": dict(Counter(actions)),
            })

            print(
                f"seed={seed} {method}: "
                f"macro-F1={metrics['macro_f1']:.4f}, "
                f"accuracy={metrics['accuracy']:.4f}"
            )
            print("  Actions:", " | ".join(actions))

        # Uniform high-fidelity control, same seed.
        set_seed(seed)
        obs, info = env.reset(seed=10_000 + seed)
        done = False

        while not done:
            obs, _, done, _, info = env.step_mix(
                fixed_mix([0]), "uniform-hi"
            )

        metrics = compute_metrics(
            data["y_val"],
            predict(env.model, data["X_val"], device),
        )
        results.append({
            "seed": int(seed),
            "method": "uniform_hi",
            "macro_f1": float(metrics["macro_f1"]),
            "accuracy": float(metrics["accuracy"]),
            "per_class": metrics["per_class"],
            "actions": ["uniform-hi"] * C.RL["episode_len"],
        })

        print(
            f"seed={seed} uniform_hi: "
            f"macro-F1={metrics['macro_f1']:.4f}, "
            f"accuracy={metrics['accuracy']:.4f}"
        )

    print("\n========== SUMMARY ==========")
    for method in ["old_rl", "new_rl_v2", "uniform_hi"]:
        values = [
            r["macro_f1"] for r in results if r["method"] == method
        ]
        print(
            f"{method}: mean={np.mean(values):.4f}, "
            f"std={np.std(values, ddof=1):.4f}"
        )

    out_path = (
        C.RESULTS_DIR / "development" / "rl_policy_comparison.json"
    )
    out_path.parent.mkdir(parents=True, exist_ok=True)

    import json
    with open(out_path, "w", encoding="utf-8") as f:
        json.dump({
            "evaluation": "validation_only",
            "seeds": seeds,
            "results": results,
        }, f, indent=2)

    print(f"\nSaved: {out_path}")


if __name__ == "__main__":
    main()
