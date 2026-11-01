"""
STAGE 1b - Confusion matrix for the baseline classifier (no augmentation).

Reads results/<arch>/no_aug.json, which baseline_no_aug.py already wrote, so this retrains
nothing and finishes in a second.

Why it belongs right after Stage 1: macro-F1 tells you the classifier is weak on the rare
classes, but not HOW it fails. The matrix shows where the missed beats go - usually fusion (F)
and supraventricular (S) beats labelled as Normal, which is exactly the error the synthetic
data is meant to fix. It is also the "before" picture for the paper's confusion-matrix figure.

    python src/plot_baseline_confusion.py                     # CNN
    python src/plot_baseline_confusion.py --arch transformer
"""
import sys, argparse
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

import config as C
from utils import load_json, results_dir


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--arch", default="cnn", choices=C.ARCHS)
    args = ap.parse_args()

    path = results_dir(args.arch) / "no_aug.json"
    if not path.exists():
        sys.exit(f"{path} not found - run baseline_no_aug.py --arch {args.arch} first.")
    runs = load_json(path)["runs"]

    counts = np.mean([np.array(r["confusion"]) for r in runs], axis=0)
    pct = np.mean([np.array(r["confusion_pct"]) for r in runs], axis=0)
    names = C.CLASS_NAMES

    print(f"\nBaseline confusion matrix ({args.arch}, mean over {len(runs)} seeds)")
    print("rows = true class, columns = predicted class, values = % of that true class\n")
    print("        " + "".join(f"{n:>8}" for n in names))
    for i, n in enumerate(names):
        print(f"{n:>5}   " + "".join(f"{pct[i, j]:>8.1f}" for j in range(len(names))))

    print("\nper class: precision / recall / F1   (mean over seeds)")
    for n in names:
        p = np.mean([r["per_class"][n]["precision"] for r in runs])
        rc = np.mean([r["per_class"][n]["recall"] for r in runs])
        f1 = np.mean([r["per_class"][n]["f1"] for r in runs])
        sup = runs[0]["per_class"][n]["support"]
        print(f"  {n}:  P {p:.3f}   R {rc:.3f}   F1 {f1:.3f}   (support {sup})")

    off = [(pct[i, j], names[i], names[j])
           for i in range(len(names)) for j in range(len(names)) if i != j]
    off.sort(reverse=True)
    print("\nlargest misclassifications (quote these in the paper):")
    for v, t, p_ in off[:5]:
        print(f"  {v:5.1f}% of true {t} predicted as {p_}")

    fig, axes = plt.subplots(1, 2, figsize=(11, 4.2))
    for ax, M, title, fmt in [(axes[0], pct, "row-normalised (%)", "{:.1f}"),
                              (axes[1], counts, "beat counts", "{:.0f}")]:
        ax.imshow(M, cmap="Blues", vmin=0, vmax=M.max())
        for i in range(len(names)):
            for j in range(len(names)):
                ax.text(j, i, fmt.format(M[i, j]), ha="center", va="center", fontsize=8,
                        color="white" if M[i, j] > 0.5 * M.max() else "black")
        ax.set_xticks(range(len(names))); ax.set_xticklabels(names)
        ax.set_yticks(range(len(names))); ax.set_yticklabels(names)
        ax.set_xlabel("predicted"); ax.set_ylabel("true"); ax.set_title(title, fontsize=10)
    fig.suptitle(f"Baseline classifier ({args.arch}), no augmentation")
    fig.tight_layout()
    out = C.FIG_DIR / f"fig_confusion_baseline_{args.arch}.png"
    fig.savefig(out, dpi=200); plt.close(fig)
    print(f"\nsaved {out}")


if __name__ == "__main__":
    main()