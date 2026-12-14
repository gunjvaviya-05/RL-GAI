
"""Validation-only targeted synthetic augmentation experiment.

Compares high-fidelity and all-tier synthetic augmentation for S and F.
Uses existing data and checkpoints; does not access the official test set.
"""
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import json
import numpy as np

import config as C
from utils import set_seed, get_device, load_data, load_tiered_pool
from classifier_model import train_classifier, predict, compute_metrics


TARGET_CLASSES = [1, 3]  # S and F
TARGET_COUNT = 5000

METHODS = {
    "sf_high": [0],
    "sf_all_tiers": [0, 1, 2],
}


def build_targeted_set(data, pool, tiers, seed):
    rng = np.random.default_rng(seed)
    X_parts = [data["X_train"]]
    y_parts = [data["y_train"]]

    original_counts = np.bincount(
        data["y_train"], minlength=C.NUM_CLASSES
    )

    added = {}
    for c in TARGET_CLASSES:
        need = max(0, TARGET_COUNT - int(original_counts[c]))
        candidates = pool["X"][
            (pool["y"] == c) & np.isin(pool["tier"], tiers)
        ]

        if need == 0:
            added[C.CLASS_NAMES[c]] = 0
            continue

        if len(candidates) == 0:
            raise ValueError(
                f"No synthetic examples available for class "
                f"{C.CLASS_NAMES[c]} and tiers {tiers}"
            )

        chosen = candidates[
            rng.choice(len(candidates), size=need, replace=len(candidates) < need)
        ]
        X_parts.append(chosen.astype(np.float32))
        y_parts.append(np.full(need, c, dtype=np.int64))
        added[C.CLASS_NAMES[c]] = int(need)

    X = np.concatenate(X_parts).astype(np.float32)
    y = np.concatenate(y_parts).astype(np.int64)
    return X, y, original_counts, added


def main():
    device = get_device()
    data = load_data()
    pool = load_tiered_pool()

    out_dir = C.RESULTS_DIR / "development"
    out_dir.mkdir(parents=True, exist_ok=True)

    all_results = {
        "evaluation": "validation_only",
        "target_count": TARGET_COUNT,
        "target_classes": ["S", "F"],
        "runs": {},
    }

    for method, tiers in METHODS.items():
        seed = C.EVAL_SEEDS[0]
        set_seed(seed)

        X, y, original_counts, added = build_targeted_set(
            data, pool, tiers, seed
        )

        print(f"\n=== {method} ===")
        print("Selected tiers:", tiers)
        print("Synthetic examples added:", added)
        print("New training counts:", {
            name: int(count)
            for name, count in zip(
                C.CLASS_NAMES, np.bincount(y, minlength=C.NUM_CLASSES)
            )
        })
        print("Training examples:", len(y))

        model, history = train_classifier(
            X,
            y,
            data["X_val"],
            data["y_val"],
            device,
            seed=seed,
            verbose=True,
            arch="cnn",
        )

        predictions = predict(model, data["X_val"], device)
        metrics = compute_metrics(data["y_val"], predictions)
        metrics["seed"] = seed
        metrics["history"] = history

        all_results["runs"][method] = metrics

        torch_path = out_dir / f"clf_{method}_cnn_seed{seed}.pt"
        import torch
        torch.save(model.state_dict(), torch_path)

        print(
            f"Validation macro-F1: {metrics['macro_f1']:.4f} | "
            f"accuracy: {metrics['accuracy']:.4f}"
        )
        for name, values in metrics["per_class"].items():
            print(
                f"  {name}: recall={values['recall']:.4f}, "
                f"F1={values['f1']:.4f}"
            )

    output_path = out_dir / "targeted_aug_validation.json"
    with open(output_path, "w", encoding="utf-8") as f:
        json.dump(all_results, f, indent=2)

    print(f"\nSaved results: {output_path}")


if __name__ == "__main__":
    main()
