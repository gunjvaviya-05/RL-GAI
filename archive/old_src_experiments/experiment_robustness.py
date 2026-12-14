
import sys
import json
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import numpy as np
import torch
import config as C
from utils import set_seed, get_device, load_data, load_tiered_pool
from classifier_model import train_classifier, predict, compute_metrics


def main():
    device = get_device()
    data = load_data()
    pool = load_tiered_pool()
    out_dir = C.RESULTS_DIR / "development"
    out_dir.mkdir(parents=True, exist_ok=True)

    # Three seeds for a quick initial robustness check.
    seeds = [11, 22, 33]
    results = []

    for seed in seeds:
        print(f"\n===== SEED {seed}: BASELINE CNN =====")
        set_seed(seed)
        baseline, _ = train_classifier(
            data["X_train"], data["y_train"],
            data["X_val"], data["y_val"],
            device, seed=seed, verbose=True, arch="cnn"
        )
        baseline_metrics = compute_metrics(
            data["y_val"], predict(baseline, data["X_val"], device)
        )
        results.append({
            "seed": seed,
            "method": "baseline",
            "macro_f1": baseline_metrics["macro_f1"],
            "accuracy": baseline_metrics["accuracy"],
            "per_class": baseline_metrics["per_class"],
        })

        print(f"\n===== SEED {seed}: F-ONLY AUGMENTATION =====")
        set_seed(seed)
        rng = np.random.default_rng(seed)
        real_f = int(np.sum(data["y_train"] == 3))
        needed = max(0, 3000 - real_f)
        candidates = pool["X"][(pool["y"] == 3) & (pool["tier"] == 0)]

        if needed and len(candidates) == 0:
            raise ValueError("No high-fidelity synthetic F beats found.")

        if needed:
            idx = rng.choice(
                len(candidates), size=needed,
                replace=len(candidates) < needed
            )
            X_train = np.concatenate([
                data["X_train"], candidates[idx].astype(np.float32)
            ])
            y_train = np.concatenate([
                data["y_train"], np.full(needed, 3, dtype=np.int64)
            ])
        else:
            X_train, y_train = data["X_train"], data["y_train"]

        augmented, _ = train_classifier(
            X_train, y_train,
            data["X_val"], data["y_val"],
            device, seed=seed, verbose=True, arch="cnn"
        )
        aug_metrics = compute_metrics(
            data["y_val"], predict(augmented, data["X_val"], device)
        )
        results.append({
            "seed": seed,
            "method": "f_only_high_3000",
            "macro_f1": aug_metrics["macro_f1"],
            "accuracy": aug_metrics["accuracy"],
            "per_class": aug_metrics["per_class"],
        })

        print(
            f"Seed {seed}: baseline F1={baseline_metrics['macro_f1']:.4f}, "
            f"F-only F1={aug_metrics['macro_f1']:.4f}"
        )

        del baseline, augmented
        if torch.cuda.is_available():
            torch.cuda.empty_cache()

    path = out_dir / "robustness_3_seeds.json"
    with open(path, "w", encoding="utf-8") as f:
        json.dump(results, f, indent=2)

    for method in ["baseline", "f_only_high_3000"]:
        vals = [r["macro_f1"] for r in results if r["method"] == method]
        print(
            f"\n{method}: mean macro-F1={np.mean(vals):.4f}, "
            f"std={np.std(vals, ddof=1):.4f}"
        )

    print(f"\nSaved results to: {path}")


if __name__ == "__main__":
    main()

