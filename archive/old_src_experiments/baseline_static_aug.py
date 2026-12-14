"""
STAGE 4 - Static (non-RL) baselines. Each trains a classifier FROM SCRATCH on a fixed dataset:

  class_weighted       imbalanced data, cross-entropy weighted by 1/sqrt(class frequency)
  ros                  random oversampling of minority classes up to AUG_TARGET beats
  smote                SMOTE (Chawla et al., 2002) up to AUG_TARGET beats
  diffusion_static     minority classes topped up with plausible diffusion beats from ALL fidelity tiers
  diffusion_static_hi  ... using ONLY high-fidelity beats   (the "screened" idea of Adib et al.)
  diffusion_static_lo  ... using ONLY low-fidelity (diverse) beats

The _hi / _lo pair is what shows whether an ADAPTIVE mix of fidelity levels (the RL agent) beats
committing to one fidelity level in advance.

    python src/baseline_static_aug.py [--arch transformer] [--only smote]
"""
import sys, argparse
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import numpy as np

import config as C
from utils import get_device, load_data, load_tiered_pool, save_json, results_dir
from classifier_model import train_classifier, predict, compute_metrics

METHODS = ["class_weighted", "ros", "smote", "diffusion_static", "diffusion_static_hi", "diffusion_static_lo"]
TIER_FILTER = {"diffusion_static": [0, 1, 2], "diffusion_static_hi": [0], "diffusion_static_lo": [2]}


def build_training_set(method, X, y, pool, seed):
    rng = np.random.default_rng(seed)
    counts = np.bincount(y, minlength=C.NUM_CLASSES)
    if method == "class_weighted":
        return X, y
    if method == "smote":
        from imblearn.over_sampling import SMOTE
        strategy = {c: max(int(counts[c]), C.AUG_TARGET) for c in C.MINORITY_CLASSES}
        k = int(min(5, counts[C.MINORITY_CLASSES].min() - 1))
        return SMOTE(sampling_strategy=strategy, k_neighbors=k, random_state=seed).fit_resample(X, y)
    Xs, ys = [X], [y]
    for c in C.MINORITY_CLASSES:
        need = C.AUG_TARGET - counts[c]
        if need <= 0:
            continue
        if method == "ros":
            Xs.append(X[rng.choice(np.where(y == c)[0], need, replace=True)])
        else:
            src = pool["X"][(pool["y"] == c) & np.isin(pool["tier"], TIER_FILTER[method])]
            Xs.append(src[rng.choice(len(src), need, replace=len(src) < need)])
        ys.append(np.full(need, c))
    return np.vstack(Xs).astype(np.float32), np.concatenate(ys)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--arch", default="cnn", choices=C.ARCHS)
    ap.add_argument("--only", choices=METHODS)
    args = ap.parse_args()
    device = get_device()
    d = load_data()
    methods = [args.only] if args.only else METHODS
    pool = load_tiered_pool() if any(m.startswith("diffusion") for m in methods) else None

    for method in methods:
        runs = []
        for seed in C.EVAL_SEEDS:
            X, y = build_training_set(method, d["X_train"], d["y_train"], pool, seed)
            cw = None
            if method == "class_weighted":
                cnt = np.bincount(y, minlength=C.NUM_CLASSES).astype(float)
                cw = (cnt.sum() / cnt) ** 0.5
                cw = cw / cw.mean()
            print(f"[{args.arch} | {method}] seed {seed}  train size {len(y)}")
            model, hist = train_classifier(X, y, d["X_val"], d["y_val"], device, seed=seed,
                                           class_weights=cw, verbose=False, arch=args.arch)
            m = compute_metrics(d["y_test"], predict(model, d["X_test"], device))
            m["seed"], m["history"] = seed, hist
            runs.append(m)
            print(f"  test macro-F1 {m['macro_f1']:.4f} | "
                  + " ".join(f"{k}:{v['f1']:.3f}" for k, v in m["per_class"].items()))
        save_json({"method": method, "arch": args.arch, "runs": runs}, results_dir(args.arch) / f"{method}.json")
        f1s = [r["macro_f1"] for r in runs]
        print(f"{method} ({args.arch}) macro-F1: {np.mean(f1s):.4f} +- {np.std(f1s):.4f}\n")


if __name__ == "__main__":
    main()