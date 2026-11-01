
import sys
from pathlib import Path
from collections import Counter

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import numpy as np
import torch
import config as C
from utils import set_seed, load_data, save_json
from classifier_model import predict, compute_metrics
from rl_environment import ACTIONS, fixed_mix
from train_rl_agent import Policy, build_env


def main():
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    data = load_data()

    # Build the CNN environment and load the existing trained RL policy.
    env = build_env(device, C.SEED, arch="cnn")

    checkpoint_path = C.CKPT_DIR / "rl_policy.pt"
    if not checkpoint_path.exists():
        raise FileNotFoundError(f"RL policy checkpoint not found: {checkpoint_path}")

    checkpoint = torch.load(
        checkpoint_path,
        map_location="cpu",
        weights_only=False,
    )

    policy = Policy(
        env.observation_space.shape[0],
        env.action_space.n,
        C.RL["hidden"],
    )
    policy.load_state_dict(checkpoint["policy"])
    policy.eval()

    def rl_choose(obs, rng):
        with torch.no_grad():
            obs_tensor = torch.as_tensor(obs, dtype=torch.float32)
            action_index = int(policy(obs_tensor).probs.argmax().item())

        # ACTIONS entries are (action_name, mix_dictionary).
        name, mix = ACTIONS[action_index]
        return mix, name

    def random_choose(obs, rng):
        action_index = int(rng.integers(len(ACTIONS)))
        name, mix = ACTIONS[action_index]
        return mix, name

    curricula = {
        "rl": rl_choose,
        "random": random_choose,
        "uniform": lambda obs, rng: (
            fixed_mix([0, 1, 2]), "uniform"
        ),
        "uniform_hi": lambda obs, rng: (
            fixed_mix([0]), "uniform-hi"
        ),
        "uniform_lo": lambda obs, rng: (
            fixed_mix([2]), "uniform-lo"
        ),
        "none": lambda obs, rng: ({}, "none"),
    }

    # Use up to three configured seeds for the initial robustness check.
    seeds = list(C.EVAL_SEEDS[:3])
    if not seeds:
        raise ValueError("C.EVAL_SEEDS is empty.")

    all_results = []

    for seed in seeds:
        print(f"\n{'=' * 18} SEED {seed} {'=' * 18}")

        for name, choose in curricula.items():
            set_seed(seed)
            rng = np.random.default_rng(seed)

            # Each curriculum starts from the same baseline model.
            obs, info = env.reset(seed=10_000 + seed)
            actions = []
            done = False

            while not done:
                mix, action_label = choose(obs, rng)
                obs, _, done, _, info = env.step_mix(mix, action_label)
                actions.append(action_label)

            # Evaluate on validation data only.
            predictions = predict(
                env.model,
                data["X_val"],
                device,
            )
            metrics = compute_metrics(data["y_val"], predictions)

            result = {
                "seed": int(seed),
                "method": name,
                "macro_f1": float(metrics["macro_f1"]),
                "accuracy": float(metrics["accuracy"]),
                "per_class": metrics["per_class"],
                "confusion_matrix": metrics.get("confusion_matrix"),
                "actions": actions,
                "action_counts": dict(Counter(actions)),
                "val_macro_f1_end": float(info["macro_f1"]),
            }
            all_results.append(result)

            print(
                f"{name:12s} "
                f"validation macro-F1={metrics['macro_f1']:.4f} "
                f"accuracy={metrics['accuracy']:.4f}"
            )
            print(f"  Actions: {' | '.join(actions)}")

    # Summarize results across seeds.
    summary = {}
    print("\n========== SUMMARY ACROSS SEEDS ==========")

    for name in curricula:
        runs = [
            result for result in all_results
            if result["method"] == name
        ]

        f1_values = [result["macro_f1"] for result in runs]
        accuracy_values = [result["accuracy"] for result in runs]

        summary[name] = {
            "macro_f1_mean": float(np.mean(f1_values)),
            "macro_f1_std": (
                float(np.std(f1_values, ddof=1))
                if len(f1_values) > 1 else 0.0
            ),
            "accuracy_mean": float(np.mean(accuracy_values)),
            "accuracy_std": (
                float(np.std(accuracy_values, ddof=1))
                if len(accuracy_values) > 1 else 0.0
            ),
            "seeds": [result["seed"] for result in runs],
        }

        print(
            f"{name:12s} "
            f"macro-F1={summary[name]['macro_f1_mean']:.4f} "
            f"+/- {summary[name]['macro_f1_std']:.4f} | "
            f"accuracy={summary[name]['accuracy_mean']:.4f} "
            f"+/- {summary[name]['accuracy_std']:.4f}"
        )

    output = {
        "arch": "cnn",
        "evaluation": "validation_only",
        "seeds": seeds,
        "summary": summary,
        "runs": all_results,
    }

    output_path = (
        C.RESULTS_DIR
        / "development"
        / "curricula_validation_3seeds.json"
    )
    output_path.parent.mkdir(parents=True, exist_ok=True)
    save_json(output, output_path)

    print(f"\nSaved results to: {output_path}")


if __name__ == "__main__":
    main()
