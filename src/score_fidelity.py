"""
STAGE 3b - Score every synthetic beat against real data and sort it into fidelity tiers.

This is where "how close is the generated beat to real arrhythmia beats?" stops being only a
report and becomes an input the RL agent can act on.

For each class c:
  1. Templates: FIDELITY['n_templates'] medoids of the real TRAINING beats of class c, one per
     cluster. Classes such as V contain several beat shapes, so a single template would sit
     between them and match none of them.
  2. DTW distance from every synthetic beat to the NEAREST of those templates  (fidelity score)
  3. Distance from every synthetic beat to its nearest real training beat of class c.
     Plausibility threshold = 99th percentile of the same distance for held-out real VALIDATION
     beats (x a small tolerance, FIDELITY['plausibility_slack']). Synthetic beats beyond it are
     rejected as implausible. The printed rejection rate is itself a result worth reporting;
     if it is above ~50% for a class, train the diffusion model longer.
  4. Remaining beats are split into tertiles of DTW distance:
        tier 0 "hi"  = closest to the real prototype   (textbook beats)
        tier 1 "mid"
        tier 2 "lo"  = farthest but still plausible   (diverse, boundary-like beats)

    python src/score_fidelity.py
Outputs: data/synthetic_pool_tiered.npz, results/fidelity_tiers.json, tier figures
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
from utils import load_data, load_raw_pool, save_json
from fidelity_metrics import dtw_to_template, dtw_to_templates, medoids, nn_dist


def main():
    cfg = C.FIDELITY
    d = load_data()
    raw = load_raw_pool()
    Xtr, ytr, Xva, yva = d["X_train"], d["y_train"], d["X_val"], d["y_val"]
    keep = {k: [] for k in ("X", "y", "w", "dtw", "nn", "tier")}
    stats, templates = {}, {}

    for c in np.unique(raw["y"]):
        c = int(c)
        name = C.CLASS_NAMES[c]
        m = raw["y"] == c
        Xs, ws = raw["X"][m], raw["w"][m]
        real_c = Xtr[ytr == c]
        tmpls = medoids(real_c, cfg["n_templates"], cfg["template_n"])
        templates[c] = tmpls

        dtw, matched = dtw_to_templates(Xs, tmpls, cfg["dtw_window"])
        nn = nn_dist(Xs, real_c)
        nn_val = nn_dist(Xva[yva == c], real_c)
        thr = float(np.percentile(nn_val, cfg["plausibility_pct"])) * cfg["plausibility_slack"]
        plausible = nn <= thr
        min_keep = max(30, int(cfg["min_keep_frac"] * len(Xs)))
        if plausible.sum() < min_keep:
            print(f"WARNING {name}: only {plausible.sum()} of {len(Xs)} synthetic beats pass the plausibility "
                  f"check - keeping the {min_keep} closest instead. The generator is not good enough for this "
                  f"class yet: train the diffusion model longer before trusting any results.")
            plausible = nn <= np.sort(nn)[min_keep - 1]
        cuts = np.percentile(dtw[plausible], [100 / 3, 200 / 3])
        tier = np.digitize(dtw, cuts)                        # 0 hi, 1 mid, 2 lo

        for k, v in (("X", Xs), ("y", np.full(len(Xs), c)), ("w", ws), ("dtw", dtw), ("nn", nn), ("tier", tier)):
            keep[k].append(v[plausible])

        real_dtw, real_matched = dtw_to_templates(Xva[yva == c], tmpls, cfg["dtw_window"])
        per_w = {}
        for w in np.unique(ws):
            mw = ws == w
            per_w[f"w={w:g}"] = {
                "generated": int(mw.sum()),
                "rejected_implausible_pct": float(100 * (~plausible[mw]).mean()),
                "mean_dtw_to_template": float(dtw[mw].mean()),
                "tier_share_pct": {cfg["tiers"][t]: float(100 * (tier[mw & plausible] == t).mean())
                                   for t in range(3)},
                "template_coverage_pct": {f"tmpl{j}": float(100 * (matched[mw & plausible] == j).mean())
                                          for j in range(len(tmpls))},
            }
        stats[name] = {"plausibility_threshold": thr, "dtw_tier_cuts": cuts.tolist(),
                       "n_templates": int(len(tmpls)),
                       "real_template_coverage_pct": {f"tmpl{j}": float(100 * (real_matched == j).mean())
                                                      for j in range(len(tmpls))},
                       "mean_dtw_real_val": float(real_dtw.mean()), "per_guidance": per_w,
                       "kept": int(plausible.sum()), "generated": int(len(Xs))}
        print(f"{name}: kept {plausible.sum()}/{len(Xs)} | mean DTW real {real_dtw.mean():.2f} | "
              + " | ".join(f"{k}: DTW {v['mean_dtw_to_template']:.2f}, rejected {v['rejected_implausible_pct']:.1f}%"
                           for k, v in per_w.items()))

    pool = {k: np.concatenate(v) for k, v in keep.items()}
    pool["X"] = pool["X"].astype(np.float32)
    pool["tier"] = pool["tier"].astype(np.int64)
    np.savez_compressed(C.DATA_DIR / "synthetic_pool_tiered.npz", **pool)
    save_json(stats, C.RESULTS_DIR / "fidelity_tiers.json")

    # Figure: example beats per class and tier, with the real templates in black
    classes = [c for c in C.MINORITY_CLASSES if c in templates]
    rng = np.random.default_rng(0)
    fig, axes = plt.subplots(len(classes), 3, figsize=(10, 2.3 * len(classes)), sharey=True, squeeze=False)
    for i, c in enumerate(classes):
        for t in range(3):
            ax = axes[i, t]
            m = (pool["y"] == c) & (pool["tier"] == t)
            for x in pool["X"][m][rng.choice(m.sum(), min(4, m.sum()), replace=False)]:
                ax.plot(x, lw=0.8, alpha=0.8)
            for j, tm in enumerate(templates[c]):
                ax.plot(tm, color="k", lw=1.4, alpha=0.9 if j == 0 else 0.45,
                        label="real templates" if j == 0 else None)
            ax.set_title(f"{C.CLASS_NAMES[c]} - {cfg['tiers'][t]} fidelity", fontsize=9)
    axes[0, 0].legend(fontsize=7)
    fig.tight_layout(); fig.savefig(C.FIG_DIR / "fig_fidelity_tiers.png", dpi=200); plt.close(fig)

    # Figure: DTW distribution per guidance weight vs real beats
    fig, axes = plt.subplots(1, len(classes), figsize=(3.4 * len(classes), 2.8), squeeze=False)
    raw_df = pd.DataFrame({"y": raw["y"], "w": raw["w"]})
    for ax, c in zip(axes[0], classes):
        m = pool["y"] == c
        for w in np.unique(raw_df["w"]):
            ax.hist(pool["dtw"][m & (pool["w"] == w)], bins=40, histtype="step", density=True, label=f"w={w:g}")
        ax.hist(dtw_to_templates(Xva[yva == c], templates[c], cfg["dtw_window"])[0], bins=40,
                density=True, alpha=0.3, color="k", label="real (val)")
        ax.set_title(C.CLASS_NAMES[c]); ax.set_xlabel("DTW to template")
    axes[0, 0].legend(fontsize=7)
    fig.tight_layout(); fig.savefig(C.FIG_DIR / "fig_dtw_by_guidance.png", dpi=200); plt.close(fig)
    print("saved data/synthetic_pool_tiered.npz, results/fidelity_tiers.json and figures")


if __name__ == "__main__":
    main()