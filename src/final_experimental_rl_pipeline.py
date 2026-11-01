
"""
FINAL RL-BASED ECG CLASSIFICATION PIPELINE

Uses existing:
- Trained RL policy
- Trained diffusion model's tiered synthetic ECG pool
- Baseline CNN checkpoint
- Existing RL environment

Evaluates on validation data only.
Does not retrain the diffusion model or overwrite checkpoints.
"""

import sys
import json
from pathlib import Path
from collections import Counter

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import numpy as np
import pandas as pd
import torch
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt

import config as C
from utils import set_seed, get_device, load_data
from classifier_model import predict, compute_metrics
from rl_environment import ACTIONS
from train_rl_agent import Policy, build_env


def main():
    # ---------------------------------------------------------
    # 1. Set up paths and device
    # ---------------------------------------------------------
    device = get_device()

    output_dir = C.RESULTS_DIR / "development" / "final_rl_output"
    output_dir.mkdir(parents=True, exist_ok=True)

    policy_path = C.CKPT_DIR / "rl_policy_improved.pt"

    if not policy_path.exists():
        raise FileNotFoundError(
            f"Trained RL policy not found: {policy_path}"
        )

    print("=" * 65)
    print("FINAL RL-BASED ECG ARRHYTHMIA CLASSIFICATION")
    print("=" * 65)
    print(f"Device: {device}")
    print(f"Policy: {policy_path}")
    print(f"Output: {output_dir}")
    print("Evaluation split: VALIDATION ONLY")

    # ---------------------------------------------------------
    # 2. Load existing data and trained policy
    # ---------------------------------------------------------
    data = load_data()

    env = build_env(device, C.SEED, arch="cnn")

    checkpoint = torch.load(
        policy_path,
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

    print("\nLoaded trained RL policy and baseline CNN.")
    print(f"Validation samples: {len(data['y_val'])}")
    print(f"ECG classes: {C.CLASS_NAMES}")

    # ---------------------------------------------------------
    # 3. Run the learned RL curriculum
    # ---------------------------------------------------------
    seeds = list(C.EVAL_SEEDS[:3])
    all_results = []
    all_actions = []
    all_confusions = []

    for seed in seeds:
        print("\n" + "-" * 65)
        print(f"Running RL curriculum | seed={seed}")
        print("-" * 65)

        set_seed(seed)

        obs, info = env.reset(seed=10_000 + int(seed))
        actions = []
        done = False

        while not done:
            obs_tensor = torch.as_tensor(
                obs, dtype=torch.float32
            )

            with torch.no_grad():
                action_id = int(
                    policy(obs_tensor).probs.argmax().item()
                )

            action_name, mix = ACTIONS[action_id]
            actions.append(action_name)

            obs, reward, done, truncated, info = env.step_mix(
                mix, action_name
            )

            if truncated:
                break

        # -----------------------------------------------------
        # 4. Evaluate the final classifier on validation data
        # -----------------------------------------------------
        y_pred = predict(
            env.model,
            data["X_val"],
            device,
        )

        metrics = compute_metrics(data["y_val"], y_pred)

        result = {
            "seed": int(seed),
            "method": "trained_rl_policy",
            "evaluation_split": "validation",
            "accuracy": metrics["accuracy"],
            "macro_f1": metrics["macro_f1"],
            "macro_precision": metrics["macro_precision"],
            "macro_recall": metrics["macro_recall"],
            "per_class": metrics["per_class"],
            "confusion": metrics["confusion"],
            "confusion_pct": metrics["confusion_pct"],
            "actions": actions,
            "action_counts": dict(Counter(actions)),
        }

        all_results.append(result)
        all_actions.append(actions)
        all_confusions.append(
            np.asarray(metrics["confusion"], dtype=np.int64)
        )

        print(f"Accuracy:       {metrics['accuracy']:.4f}")
        print(f"Macro precision:{metrics['macro_precision']:.4f}")
        print(f"Macro recall:   {metrics['macro_recall']:.4f}")
        print(f"Macro-F1:       {metrics['macro_f1']:.4f}")
        print("Selected actions:", " | ".join(actions))

        for class_name, values in metrics["per_class"].items():
            print(
                f"  {class_name}: "
                f"Precision={values['precision']:.4f}, "
                f"Recall={values['recall']:.4f}, "
                f"F1={values['f1']:.4f}, "
                f"Support={values['support']}"
            )

    # ---------------------------------------------------------
    # 5. Calculate mean and standard deviation across seeds
    # ---------------------------------------------------------
    metric_names = [
        "accuracy",
        "macro_f1",
        "macro_precision",
        "macro_recall",
    ]

    summary = {}

    for metric_name in metric_names:
        values = [r[metric_name] for r in all_results]
        summary[metric_name] = {
            "mean": float(np.mean(values)),
            "std": float(np.std(values, ddof=1))
            if len(values) > 1 else 0.0,
            "per_seed": [float(v) for v in values],
        }

    print("\n" + "=" * 65)
    print("FINAL RL RESULTS: MEAN +/- STANDARD DEVIATION")
    print("=" * 65)

    for name, values in summary.items():
        print(
            f"{name:18s}: "
            f"{values['mean']:.4f} +/- {values['std']:.4f}"
        )

    # ---------------------------------------------------------
    # 6. Save complete JSON results
    # ---------------------------------------------------------
    json_path = output_dir / "final_rl_results.json"

    with open(json_path, "w", encoding="utf-8") as f:
        json.dump(
            {
                "method": "trained_rl_policy",
                "architecture": "cnn",
                "evaluation_split": "validation",
                "seeds": [int(s) for s in seeds],
                "summary": summary,
                "runs": all_results,
            },
            f,
            indent=2,
        )

    # ---------------------------------------------------------
    # 7. Save summary and per-class CSV files
    # ---------------------------------------------------------
    summary_rows = []

    for name, values in summary.items():
        summary_rows.append({
            "metric": name,
            "mean": values["mean"],
            "std": values["std"],
        })

    pd.DataFrame(summary_rows).to_csv(
        output_dir / "final_metrics_summary.csv",
        index=False,
    )

    class_rows = []

    for result in all_results:
        for class_name, values in result["per_class"].items():
            class_rows.append({
                "seed": result["seed"],
                "class": class_name,
                **values,
            })

    pd.DataFrame(class_rows).to_csv(
        output_dir / "per_class_metrics.csv",
        index=False,
    )

    action_rows = []

    for seed, actions in zip(seeds, all_actions):
        for round_number, action in enumerate(actions, start=1):
            action_rows.append({
                "seed": int(seed),
                "round": round_number,
                "selected_action": action,
            })

    pd.DataFrame(action_rows).to_csv(
        output_dir / "rl_action_history.csv",
        index=False,
    )

    # ---------------------------------------------------------
    # 8. Plot mean per-class F1 across seeds
    # ---------------------------------------------------------
    class_names = list(C.CLASS_NAMES)
    class_f1_means = []
    class_f1_stds = []

    for class_name in class_names:
        values = [
            r["per_class"][class_name]["f1"]
            for r in all_results
        ]
        class_f1_means.append(float(np.mean(values)))
        class_f1_stds.append(
            float(np.std(values, ddof=1))
            if len(values) > 1 else 0.0
        )

    plt.figure(figsize=(8, 5))
    plt.bar(
        class_names,
        class_f1_means,
        yerr=class_f1_stds,
        capsize=5,
    )
    plt.ylim(0, 1.05)
    plt.xlabel("ECG Class")
    plt.ylabel("F1 Score")
    plt.title("RL-Based ECG Classification: Per-Class F1")
    plt.grid(axis="y", alpha=0.3)
    plt.tight_layout()
    plt.savefig(
        output_dir / "per_class_f1.png",
        dpi=200,
    )
    plt.close()

    # ---------------------------------------------------------
    # 9. Plot aggregate row-normalized confusion matrix
    # ---------------------------------------------------------
    total_cm = np.sum(all_confusions, axis=0)
    row_totals = total_cm.sum(axis=1, keepdims=True)

    normalized_cm = (
        total_cm / np.maximum(row_totals, 1)
    ) * 100.0

    fig, ax = plt.subplots(figsize=(7, 6))
    image = ax.imshow(normalized_cm, interpolation="nearest")
    fig.colorbar(image, ax=ax, label="Percentage (%)")

    ax.set(
        xticks=np.arange(len(class_names)),
        yticks=np.arange(len(class_names)),
        xticklabels=class_names,
        yticklabels=class_names,
        xlabel="Predicted Class",
        ylabel="True Class",
        title="RL Policy: Aggregate Validation Confusion Matrix",
    )

    for i in range(len(class_names)):
        for j in range(len(class_names)):
            ax.text(
                j,
                i,
                f"{normalized_cm[i, j]:.1f}",
                ha="center",
                va="center",
            )

    fig.tight_layout()
    fig.savefig(
        output_dir / "confusion_matrix.png",
        dpi=200,
    )
    plt.close(fig)

    # ---------------------------------------------------------
    # 10. Plot the policy's selected actions
    # ---------------------------------------------------------
    action_names = [a[0] for a in ACTIONS]
    action_to_id = {
        name: i for i, name in enumerate(action_names)
    }

    fig, axes = plt.subplots(
        len(all_actions),
        1,
        figsize=(12, max(3, 2.5 * len(all_actions))),
        squeeze=False,
    )

    for index, (seed, actions) in enumerate(
        zip(seeds, all_actions)
    ):
        ids = [action_to_id[a] for a in actions]
        ax = axes[index, 0]

        ax.step(
            range(1, len(ids) + 1),
            ids,
            where="mid",
        )
        ax.set_yticks(range(len(action_names)))
        ax.set_yticklabels(action_names)
        ax.set_xlabel("Curriculum Round")
        ax.set_ylabel("Action")
        ax.set_title(f"RL Policy Actions — Seed {seed}")
        ax.grid(alpha=0.25)

    fig.tight_layout()
    fig.savefig(
        output_dir / "rl_action_history.png",
        dpi=200,
    )
    plt.close(fig)

    # ---------------------------------------------------------
    # 11. Write a concise final report
    # ---------------------------------------------------------
    report_path = output_dir / "FINAL_REPORT.txt"

    with open(report_path, "w", encoding="utf-8") as f:
        f.write("RL-BASED ECG ARRHYTHMIA CLASSIFICATION\n")
        f.write("=" * 50 + "\n\n")
        f.write("Evaluation split: validation\n")
        f.write("Classifier: CNN\n")
        f.write("Policy: existing trained RL policy\n")
        f.write(f"Seeds: {seeds}\n\n")

        f.write("SUMMARY METRICS\n")
        for name, values in summary.items():
            f.write(
                f"{name}: {values['mean']:.6f} "
                f"+/- {values['std']:.6f}\n"
            )

        f.write("\nPER-SEED RESULTS\n")
        for result in all_results:
            f.write(
                f"Seed {result['seed']}: "
                f"accuracy={result['accuracy']:.6f}, "
                f"macro-F1={result['macro_f1']:.6f}\n"
            )
            f.write(
                "Actions: " + ", ".join(result["actions"]) + "\n"
            )

        f.write(
            "\nInterpretation note: these are validation results, "
            "not an untouched independent test evaluation. "
            "Report the actual selected actions; do not describe "
            "the policy as adaptive if it repeatedly selects one action.\n"
        )

    print("\n" + "=" * 65)
    print("PIPELINE COMPLETED")
    print("=" * 65)
    print(f"Results folder: {output_dir}")
    print("Generated files:")
    for filename in [
        "final_rl_results.json",
        "final_metrics_summary.csv",
        "per_class_metrics.csv",
        "rl_action_history.csv",
        "per_class_f1.png",
        "confusion_matrix.png",
        "rl_action_history.png",
        "FINAL_REPORT.txt",
    ]:
        print(f"  {output_dir / filename}")


if __name__ == "__main__":
    main()
