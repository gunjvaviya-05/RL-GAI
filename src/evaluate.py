"""
STAGE 7 - Build the paper's results tables and figures from results/<arch>/*.json.

Outputs (per architecture)
  results/final_table_<arch>.md / .csv          main comparison (mean +- std over seeds)
  results/figures/fig_per_class_f1_<arch>.png   per-class F1 bars
  results/figures/fig_confusion_<arch>.png      confusion matrices: no-aug vs static diffusion vs RL
  results/figures/fig_rl_policy_<arch>.png      which (class, fidelity tier) the policy picks, and when
and, if both architectures have results, results/architecture_transfer.md

"Net improvement" follows Adib et al. (2022): sum over classes of the change in the diagonal of the
row-normalised confusion matrix (%) versus no augmentation; "minor" uses the two rarest classes (F, S).

    python src/evaluate.py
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
from utils import load_json, results_dir

METHODS = [
    ("no_aug", "No augmentation"),
    ("class_weighted", "Class-weighted loss"),
    ("ros", "Random oversampling"),
    ("smote", "SMOTE"),
    ("diffusion_static", "Static diffusion (all tiers)"),
    ("diffusion_static_hi", "Static diffusion (hi only)"),
    ("diffusion_static_lo", "Static diffusion (lo only)"),
    ("curriculum_none", "Curriculum: real only"),
    ("curriculum_random", "Curriculum: random"),
    ("curriculum_uniform", "Curriculum: uniform, all tiers"),
    ("curriculum_uniform_hi", "Curriculum: uniform, hi"),
    ("curriculum_uniform_lo", "Curriculum: uniform, lo"),
    ("curriculum_rl", "Curriculum: RL fidelity-aware (ours)"),
]
LABEL = dict(METHODS)
MINOR = [C.CLASS_NAMES.index("F"), C.CLASS_NAMES.index("S")]


def write_table(df, stem):
    df.to_csv(C.RESULTS_DIR / f"{stem}.csv", index=False)
    with open(C.RESULTS_DIR / f"{stem}.md", "w") as f:
        try:
            f.write(df.to_markdown(index=False))      # needs `pip install tabulate`
        except ImportError:
            f.write(df.to_string(index=False))


def evaluate_arch(arch):
    rdir = results_dir(arch)
    res = {k: load_json(rdir / f"{k}.json")["runs"] for k, _ in METHODS if (rdir / f"{k}.json").exists()}
    if "no_aug" not in res:
        print(f"[{arch}] no results yet - skipped")
        return None
    ref_diag = np.mean([np.diag(np.array(r["confusion_pct"])) for r in res["no_aug"]], axis=0)
    rows = []
    for key, label in METHODS:
        if key not in res:
            continue
        runs = res[key]
        f1 = np.array([r["macro_f1"] for r in runs])
        diag = np.mean([np.diag(np.array(r["confusion_pct"])) for r in runs], axis=0)
        row = {"Method": label, "Macro-F1": f"{f1.mean():.4f} ± {f1.std():.4f}",
               "Accuracy": f"{np.mean([r['accuracy'] for r in runs]):.4f}",
               "Macro-Recall": f"{np.mean([r['macro_recall'] for r in runs]):.4f}"}
        for c in C.CLASS_NAMES:
            row[f"F1 {c}"] = f"{np.mean([r['per_class'][c]['f1'] for r in runs]):.3f}"
        row["Net impr. total (%)"] = f"{(diag - ref_diag).sum():+.1f}"
        row["Net impr. minor (%)"] = f"{(diag - ref_diag)[MINOR].sum():+.1f}"
        row["seeds"] = len(runs)
        row["_f1"] = f1.mean()
        rows.append(row)
    df = pd.DataFrame(rows)
    write_table(df.drop(columns="_f1"), f"final_table_{arch}")
    print(f"\n===== {arch} =====")
    print(df.drop(columns="_f1").to_string(index=False))

    keys = [k for k, _ in METHODS if k in res]
    x = np.arange(C.NUM_CLASSES)
    w = 0.85 / len(keys)
    fig, ax = plt.subplots(figsize=(13, 4))
    for i, k in enumerate(keys):
        vals = [np.mean([r["per_class"][c]["f1"] for r in res[k]]) for c in C.CLASS_NAMES]
        ax.bar(x + i * w - 0.425 + w / 2, vals, w, label=LABEL[k])
    ax.set_xticks(x); ax.set_xticklabels(C.CLASS_NAMES); ax.set_ylabel("test F1"); ax.set_ylim(0, 1.05)
    ax.legend(fontsize=6, ncol=4); ax.set_title(f"Per-class F1 on the held-out test set ({arch})")
    fig.tight_layout(); fig.savefig(C.FIG_DIR / f"fig_per_class_f1_{arch}.png", dpi=200); plt.close(fig)

    show = [k for k in ("no_aug", "diffusion_static", "curriculum_rl") if k in res]
    fig, axes = plt.subplots(1, len(show), figsize=(4.2 * len(show), 3.8), squeeze=False)
    for ax, k in zip(axes[0], show):
        cm = np.mean([np.array(r["confusion_pct"]) for r in res[k]], axis=0)
        ax.imshow(cm, cmap="Blues", vmin=0, vmax=100)
        for i in range(C.NUM_CLASSES):
            for j in range(C.NUM_CLASSES):
                ax.text(j, i, f"{cm[i, j]:.1f}", ha="center", va="center", fontsize=7,
                        color="white" if cm[i, j] > 50 else "black")
        ax.set_xticks(range(5)); ax.set_xticklabels(C.CLASS_NAMES); ax.set_yticks(range(5)); ax.set_yticklabels(C.CLASS_NAMES)
        ax.set_xlabel("predicted"); ax.set_ylabel("true"); ax.set_title(LABEL[k], fontsize=9)
    fig.tight_layout(); fig.savefig(C.FIG_DIR / f"fig_confusion_{arch}.png", dpi=200); plt.close(fig)

    if "curriculum_rl" in res:
        tiers = C.FIDELITY["tiers"]
        seqs = [r["actions"] for r in res["curriculum_rl"]]
        T = len(seqs[0])
        ct = np.zeros((len(C.MINORITY_CLASSES), len(tiers)))           # class x tier counts
        tier_round = np.zeros((len(tiers) + 1, T))                      # tier (+none) x round
        for seq in seqs:
            for t, a in enumerate(seq):
                if a == "none":
                    tier_round[-1, t] += 1
                    continue
                cname, tname = a.split("-")
                ct[C.MINORITY_CLASSES.index(C.CLASS_NAMES.index(cname)), tiers.index(tname)] += 1
                tier_round[tiers.index(tname), t] += 1
        fig, axes = plt.subplots(1, 2, figsize=(11, 3.4))
        axes[0].imshow(ct / max(ct.sum(), 1), cmap="Reds")
        axes[0].set_xticks(range(len(tiers))); axes[0].set_xticklabels(tiers)
        axes[0].set_yticks(range(len(C.MINORITY_CLASSES))); axes[0].set_yticklabels([C.CLASS_NAMES[c] for c in C.MINORITY_CLASSES])
        axes[0].set_title("Share of rounds: class x fidelity tier")
        axes[1].imshow(tier_round / len(seqs), aspect="auto", cmap="Reds", vmin=0, vmax=1)
        axes[1].set_yticks(range(len(tiers) + 1)); axes[1].set_yticklabels(tiers + ["none"])
        axes[1].set_xticks(range(T)); axes[1].set_xticklabels(range(1, T + 1)); axes[1].set_xlabel("curriculum round")
        axes[1].set_title("Fidelity tier chosen per round")
        fig.tight_layout(); fig.savefig(C.FIG_DIR / f"fig_rl_policy_{arch}.png", dpi=200); plt.close(fig)
    return df


def main():
    tables = {arch: evaluate_arch(arch) for arch in C.ARCHS}
    if all(t is not None for t in tables.values()):
        a, b = C.ARCHS
        merged = tables[a][["Method", "Macro-F1"]].merge(tables[b][["Method", "Macro-F1"]], on="Method",
                                                          suffixes=(f" ({a})", f" ({b})"))
        write_table(merged, "architecture_transfer")
        print("\n===== architecture transfer =====")
        print(merged.to_string(index=False))
    print("\nsaved results/final_table_*.{md,csv} and figures")


if __name__ == "__main__":
    main()