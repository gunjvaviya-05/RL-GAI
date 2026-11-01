"""
STAGE 3c - How good is the generator? (The core Generative-AI evaluation.)

For every class x guidance weight:
  * Wang et al. (CinC 2024) metrics on average beats: ED, DTW, PCC, KLD  -> comparable with their Table 2
  * MMD real-vs-synthetic, next to the real-vs-real floor (distribution-level, catches low diversity)
  * Memorisation ratio: median nearest-real distance of synthetic beats / same for held-out real beats
    (~1 healthy, << 1 = the model copies training beats)
  * roughness_ratio / hf_power_ratio: is the generated fine detail like real ECG? 1.0 = identical,
    well below 1.0 = over-smoothed beats. Raise DIFF["ddim_steps"] if these are low.
For every guidance weight:
  * TSTR (Train on Synthetic, Test on Real) macro-F1, compared with TRTR (the no-augmentation baseline)

    python src/eval_synthetic.py
Outputs: results/synthetic_quality.json, results/synthetic_quality_table.csv, figures
"""
import sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

import config as C
from utils import set_seed, get_device, load_data, load_raw_pool, save_json, load_json, results_dir
from classifier_model import train_classifier, predict, compute_metrics
from fidelity_metrics import wang_metrics, mmd_rbf, nn_dist, smoothness_stats


def main():
    cfg = C.SYNTH_EVAL
    set_seed(C.SEED)
    rng = np.random.default_rng(C.SEED)
    device = get_device()
    d = load_data()
    raw = load_raw_pool()
    Xtr, ytr, Xva, yva = d["X_train"], d["y_train"], d["X_val"], d["y_val"]
    take = lambda A, n: A[rng.choice(len(A), min(n, len(A)), replace=False)]
    ws = np.unique(raw["w"])

    rows = []
    for c in np.unique(raw["y"]):
        c = int(c)
        real_tr, real_va = Xtr[ytr == c], Xva[yva == c]
        n = cfg["n_mmd"]
        floor = mmd_rbf(take(real_tr, n), take(real_va, n))
        nn_real = np.median(nn_dist(take(real_va, n), real_tr))
        for w in ws:
            syn = raw["X"][(raw["y"] == c) & (raw["w"] == w)]
            row = {"class": C.CLASS_NAMES[c], "guidance_w": float(w)}
            row.update(wang_metrics(real_tr, syn, window=C.FIDELITY["dtw_window"], bins=cfg["kld_bins"]))
            row["MMD"] = mmd_rbf(take(real_tr, n), take(syn, n))
            row["MMD_real_floor"] = floor
            row["memorisation_ratio"] = float(np.median(nn_dist(take(syn, n), real_tr)) / nn_real)
            sm = smoothness_stats(take(real_tr, n), take(syn, n))
            row["roughness_ratio"] = sm["roughness_ratio"]
            row["hf_power_ratio"] = sm["hf_power_ratio_syn_over_real"]
            rows.append(row)
            print(f"{row['class']} w={w:g}: ED {row['ED']:.3f} DTW {row['DTW']:.3f} PCC {row['PCC']:.3f} "
                  f"KLD {row['KLD']:.4f} | MMD {row['MMD']:.4f} (floor {floor:.4f}) | "
                  f"mem {row['memorisation_ratio']:.2f} | roughness {row['roughness_ratio']:.2f} "
                  f"| HF {row['hf_power_ratio']:.2f}")
    df = pd.DataFrame(rows)
    df.to_csv(C.RESULTS_DIR / "synthetic_quality_table.csv", index=False)

    # TSTR per guidance weight (CNN classifier trained ONLY on synthetic beats of all 5 classes)
    tstr = {}
    for w in ws:
        Xs, ys = [], []
        for c in np.unique(raw["y"]):
            src = raw["X"][(raw["y"] == c) & (raw["w"] == w)][:cfg["tstr_per_class"]]
            Xs.append(src); ys.append(np.full(len(src), c))
        model, _ = train_classifier(np.vstack(Xs), np.concatenate(ys), Xva, yva, device, seed=0,
                                    epochs=cfg["tstr_epochs"], verbose=False)
        m = compute_metrics(d["y_test"], predict(model, d["X_test"], device))
        tstr[f"w={w:g}"] = {"macro_f1": m["macro_f1"], "per_class_f1": {k: v["f1"] for k, v in m["per_class"].items()}}
        print(f"TSTR w={w:g}: macro-F1 {m['macro_f1']:.4f}")
    trtr_path = results_dir("cnn") / "no_aug.json"
    trtr = load_json(trtr_path)["runs"][0]["macro_f1"] if trtr_path.exists() else None
    print(f"TRTR (real data, no augmentation): {trtr if trtr is not None else 'run baseline_no_aug.py first'}")
    save_json({"per_class_guidance": rows, "TSTR": tstr, "TRTR_macro_f1": trtr}, C.RESULTS_DIR / "synthetic_quality.json")

    # Figure: real vs synthetic mean +- std for each class (columns) and guidance weight (rows)
    classes = [int(c) for c in np.unique(raw["y"])]
    fig, axes = plt.subplots(len(ws), len(classes), figsize=(3.1 * len(classes), 2.4 * len(ws)), sharey=True, squeeze=False)
    for i, w in enumerate(ws):
        for j, c in enumerate(classes):
            ax = axes[i, j]
            for arr, col, lab in [(Xtr[ytr == c], "tab:blue", "real"),
                                  (raw["X"][(raw["y"] == c) & (raw["w"] == w)], "tab:red", "diffusion")]:
                mu, sd = arr.mean(0), arr.std(0)
                ax.plot(mu, color=col, label=lab)
                ax.fill_between(np.arange(len(mu)), mu - sd, mu + sd, color=col, alpha=0.2)
            ax.set_title(f"{C.CLASS_NAMES[c]}, w={w:g}", fontsize=9)
    axes[0, 0].legend(fontsize=7)
    fig.tight_layout(); fig.savefig(C.FIG_DIR / "fig_real_vs_synthetic_by_guidance.png", dpi=200); plt.close(fig)

    # Figure: zoomed texture - does the generated fine detail look like real ECG?
    w0 = ws[0]
    fig, axes = plt.subplots(2, len(classes), figsize=(3.1 * len(classes), 4.2), squeeze=False)
    for j, c in enumerate(classes):
        pair = [(Xtr[ytr == c][0], "real", "tab:blue"),
                (raw["X"][(raw["y"] == c) & (raw["w"] == w0)][0], "diffusion", "tab:red")]
        for i, (sig, lab, col) in enumerate(pair):
            axes[i, j].plot(np.arange(40, 100), sig[40:100], color=col, lw=1.0, marker="o", ms=2)
            axes[i, j].set_title(f"{C.CLASS_NAMES[c]} - {lab}", fontsize=9)
    fig.suptitle("Zoom on 60 samples: fine-scale texture, real vs generated")
    fig.tight_layout(); fig.savefig(C.FIG_DIR / "fig_texture_zoom.png", dpi=200); plt.close(fig)
    print("saved results/synthetic_quality.json, synthetic_quality_table.csv and figures")


if __name__ == "__main__":
    main()