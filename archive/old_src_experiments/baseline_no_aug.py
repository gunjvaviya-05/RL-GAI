"""
STAGE 1 - Baseline: classifier trained on the imbalanced data with no augmentation.

Trains one model per seed in EVAL_SEEDS and saves the seed-0 model to
checkpoints/clf_baseline_<arch>.pt - the STARTING POINT of every curriculum episode.

    python src/baseline_no_aug.py                     # CNN (used inside the RL loop)
    python src/baseline_no_aug.py --arch transformer  # for the architecture-transfer test
"""
import sys, argparse
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import numpy as np
import torch

import config as C
from utils import get_device, load_data, save_json, results_dir
from classifier_model import train_classifier, predict, compute_metrics


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--arch", default="cnn", choices=C.ARCHS)
    args = ap.parse_args()
    device = get_device()
    d = load_data()
    runs = []
    for i, seed in enumerate(C.EVAL_SEEDS):
        print(f"[{args.arch} | no_aug] seed {seed}")
        model, hist = train_classifier(d["X_train"], d["y_train"], d["X_val"], d["y_val"], device,
                                       seed=seed, arch=args.arch)
        m = compute_metrics(d["y_test"], predict(model, d["X_test"], device))
        m["seed"], m["history"] = seed, hist
        runs.append(m)
        print(f"  test macro-F1 {m['macro_f1']:.4f} | per-class F1 "
              + " ".join(f"{k}:{v['f1']:.3f}" for k, v in m["per_class"].items()))
        if i == 0:
            torch.save(model.state_dict(), C.CKPT_DIR / f"clf_baseline_{args.arch}.pt")
    save_json({"method": "no_aug", "arch": args.arch, "runs": runs}, results_dir(args.arch) / "no_aug.json")
    f1s = [r["macro_f1"] for r in runs]
    print(f"no_aug ({args.arch}) macro-F1: {np.mean(f1s):.4f} +- {np.std(f1s):.4f}")


if __name__ == "__main__":
    main()