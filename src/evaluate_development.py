
"""Validation-only evaluation of existing ECG classifier checkpoints.

Does not train models, modify checkpoints, or access the official test set.
Run from the project root:
    python src/evaluate_development.py
"""
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import json
import numpy as np
import torch

import config as C
from utils import get_device, load_data
from classifier_model import build_classifier, predict, compute_metrics


def main():
    device = get_device()
    data = load_data()
    output_dir = C.RESULTS_DIR / "development"
    output_dir.mkdir(parents=True, exist_ok=True)

    results = {
        "evaluation": "validation_only",
        "note": (
            "These are validation metrics, not final held-out test metrics. "
            "Existing checkpoints are evaluated without retraining."
        ),
        "models": {},
    }

    print(f"Device: {device}")
    print(f"Validation examples: {len(data['y_val'])}")
    print("Official test set will not be loaded for evaluation.")

    for arch in C.ARCHS:
        checkpoint = C.CKPT_DIR / f"clf_baseline_{arch}.pt"

        if not checkpoint.exists():
            print(f"SKIP {arch}: checkpoint not found at {checkpoint}")
            continue

        model = build_classifier(arch).to(device)
        state = torch.load(
            checkpoint,
            map_location=device,
            weights_only=True,
        )
        model.load_state_dict(state)

        y_pred = predict(model, data["X_val"], device)
        metrics = compute_metrics(data["y_val"], y_pred)

        results["models"][arch] = metrics

        print(f"\n--- {arch.upper()} baseline: validation ---")
        print(f"Accuracy:  {metrics['accuracy']:.4f}")
        print(f"Macro-F1:  {metrics['macro_f1']:.4f}")
        print(f"Macro-recall: {metrics['macro_recall']:.4f}")
        print("Per-class F1:")
        for class_name, values in metrics["per_class"].items():
            print(
                f"  {class_name}: F1={values['f1']:.4f}, "
                f"precision={values['precision']:.4f}, "
                f"recall={values['recall']:.4f}, "
                f"support={values['support']}"
            )

    out_path = output_dir / "baseline_validation_metrics.json"
    with open(out_path, "w", encoding="utf-8") as f:
        json.dump(results, f, indent=2)

    print(f"\nSaved validation metrics to: {out_path}")


if __name__ == "__main__":
    main()
