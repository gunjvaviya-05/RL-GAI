
"""F-only high-fidelity synthetic ECG augmentation.
Validation-only experiment. Does not access the official test set.
"""
import sys
import json
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import numpy as np
import torch
import config as C
from utils import set_seed, get_device, load_data, load_tiered_pool
from classifier_model import train_classifier, predict, compute_metrics


TARGET_CLASS = 3  # F class
TARGET_COUNT = 3000


def main():
    device = get_device()
    data = load_data()
    pool = load_tiered_pool()

    seed = C.EVAL_SEEDS[0]
    set_seed(seed)
    rng = np.random.default_rng(seed)

    X_train = data["X_train"]
    y_train = data["y_train"]

    real_count = int(np.sum(y_train == TARGET_CLASS))
    needed = max(0, TARGET_COUNT - real_count)

    candidates = pool["X"][
        (pool["y"] == TARGET_CLASS) & (pool["tier"] == 0)
    ]

    if needed > 0 and len(candidates) == 0:
        raise ValueError("No high-fidelity synthetic F beats found.")

    if needed:
        indices = rng.choice(
            len(candidates),
            size=needed,
            replace=len(candidates) < needed,
        )
        X_synthetic = candidates[indices].astype(np.float32)
        y_synthetic = np.full(needed, TARGET_CLASS, dtype=np.int64)

        X_train = np.concatenate([X_train, X_synthetic])
        y_train = np.concatenate([y_train, y_synthetic])

    print(
        "Training counts:",
        {
            name: int(count)
            for name, count in zip(
                C.CLASS_NAMES,
                np.bincount(y_train, minlength=C.NUM_CLASSES),
            )
        },
    )
    print(f"Added synthetic F beats: {needed}")

    model, history = train_classifier(
        X_train,
        y_train,
        data["X_val"],
        data["y_val"],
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

    metrics_path = out_dir / "f_only_high_3000_seed0.json"
    checkpoint_path = out_dir / "clf_f_only_high_3000_seed0.pt"

    with open(metrics_path, "w", encoding="utf-8") as f:
        json.dump(metrics, f, indent=2)

    torch.save(model.state_dict(), checkpoint_path)

    print("\n=== F-only high-fidelity augmentation ===")
    print(f"Validation macro-F1: {metrics['macro_f1']:.4f}")
    print(f"Validation accuracy: {metrics['accuracy']:.4f}")

    for name, values in metrics["per_class"].items():
        print(
            f"{name}: recall={values['recall']:.4f}, "
            f"F1={values['f1']:.4f}"
        )

    print(f"Saved metrics: {metrics_path}")
    print(f"Saved checkpoint: {checkpoint_path}")


if __name__ == "__main__":
    main()

