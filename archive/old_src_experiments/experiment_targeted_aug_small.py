
"""Smaller high-fidelity S+F augmentation experiment.
Validation-only; does not access the official test set.
"""
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import json
import numpy as np
import torch

import config as C
from utils import set_seed, get_device, load_data, load_tiered_pool
from classifier_model import train_classifier, predict, compute_metrics

TARGET_CLASSES = [1, 3]  # S and F
TARGET_COUNT = 3000


def main():
    device = get_device()
    data = load_data()
    pool = load_tiered_pool()
    seed = C.EVAL_SEEDS[0]
    set_seed(seed)
    rng = np.random.default_rng(seed)

    X_parts = [data["X_train"]]
    y_parts = [data["y_train"]]
    counts = np.bincount(data["y_train"], minlength=C.NUM_CLASSES)

    for c in TARGET_CLASSES:
        need = max(0, TARGET_COUNT - int(counts[c]))
        candidates = pool["X"][
            (pool["y"] == c) & (pool["tier"] == 0)
        ]

        if need:
            indices = rng.choice(
                len(candidates),
                size=need,
                replace=len(candidates) < need,
            )
            X_parts.append(candidates[indices].astype(np.float32))
            y_parts.append(np.full(need, c, dtype=np.int64))

    X = np.concatenate(X_parts).astype(np.float32)
    y = np.concatenate(y_parts).astype(np.int64)

    print("Training counts:", {
        name: int(count)
        for name, count in zip(
            C.CLASS_NAMES, np.bincount(y, minlength=C.NUM_CLASSES)
        )
    })

    model, history = train_classifier(
        X, y,
        data["X_val"], data["y_val"],
        device,
        seed=seed,
        verbose=True,
        arch="cnn",
    )

    metrics = compute_metrics(
        data["y_val"],
        predict(model, data["X_val"], device),
    )
    metrics["seed"] = seed
    metrics["history"] = history

    out_dir = C.RESULTS_DIR / "development"
    out_dir.mkdir(parents=True, exist_ok=True)

    metrics_path = out_dir / "targeted_sf_high_3000_seed0.json"
    with open(metrics_path, "w", encoding="utf-8") as f:
        json.dump(metrics, f, indent=2)

    torch.save(
        model.state_dict(),
        out_dir / "clf_targeted_sf_high_3000_seed0.pt",
    )

    print("\n=== S+F high-fidelity, target 3000 ===")
    print(f"Validation macro-F1: {metrics['macro_f1']:.4f}")
    print(f"Validation accuracy: {metrics['accuracy']:.4f}")

    for name, values in metrics["per_class"].items():
        print(
            f"{name}: recall={values['recall']:.4f}, "
            f"F1={values['f1']:.4f}"
        )

    print(f"Saved metrics: {metrics_path}")


if __name__ == "__main__":
    main()
