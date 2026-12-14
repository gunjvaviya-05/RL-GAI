
"""Development experiment: class-weighted CNN training.

Uses training data for fitting and validation data for model selection.
Does not load the official test set or overwrite existing checkpoints/results.
"""
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import json
import numpy as np
import torch

import config as C
from utils import set_seed, get_device, load_data
from classifier_model import train_classifier, predict, compute_metrics


def main():
    device = get_device()
    data = load_data()
    out_dir = C.RESULTS_DIR / "development"
    out_dir.mkdir(parents=True, exist_ok=True)

    y = data["y_train"]
    counts = np.bincount(y, minlength=C.NUM_CLASSES).astype(np.float64)

    # Same weighting rule as the existing static baseline.
    weights = np.sqrt(counts.sum() / counts)
    weights /= weights.mean()

    print("Training counts:", dict(zip(C.CLASS_NAMES, counts.astype(int))))
    print("Class weights:", dict(zip(C.CLASS_NAMES, weights.round(3))))
    print(f"Device: {device}")

    all_runs = []

    # Start with one seed to keep the first experiment manageable.
    seed = C.EVAL_SEEDS[0]
    set_seed(seed)

    model, history = train_classifier(
        data["X_train"],
        data["y_train"],
        data["X_val"],
        data["y_val"],
        device,
        seed=seed,
        class_weights=weights,
        verbose=True,
        arch="cnn",
    )

    val_pred = predict(model, data["X_val"], device)
    metrics = compute_metrics(data["y_val"], val_pred)
    metrics["seed"] = seed
    metrics["history"] = history
    all_runs.append(metrics)

    print("\n=== Class-weighted CNN: validation results ===")
    print(f"Accuracy: {metrics['accuracy']:.4f}")
    print(f"Macro-F1: {metrics['macro_f1']:.4f}")
    print(f"Macro-recall: {metrics['macro_recall']:.4f}")

    for name, values in metrics["per_class"].items():
        print(
            f"{name}: precision={values['precision']:.4f}, "
            f"recall={values['recall']:.4f}, "
            f"F1={values['f1']:.4f}"
        )

    payload = {
        "method": "class_weighted",
        "arch": "cnn",
        "evaluation": "validation_only",
        "class_weights": dict(zip(C.CLASS_NAMES, weights.tolist())),
        "runs": all_runs,
    }

    output_path = out_dir / "class_weighted_cnn_seed0.json"
    with open(output_path, "w", encoding="utf-8") as f:
        json.dump(payload, f, indent=2)

    # Save to a separate file, never the original baseline checkpoint.
    checkpoint_path = out_dir / "clf_class_weighted_cnn_seed0.pt"
    torch.save(model.state_dict(), checkpoint_path)

    print(f"\nSaved metrics: {output_path}")
    print(f"Saved model:   {checkpoint_path}")


if __name__ == "__main__":
    main()
