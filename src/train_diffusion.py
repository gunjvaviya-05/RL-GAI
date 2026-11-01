"""
STAGE 2 - Train the class-conditional diffusion model on the TRAINING split only.

    python src/train_diffusion.py            # start (or automatically resume if a checkpoint exists)
    python src/train_diffusion.py --fresh    # ignore any existing checkpoint

Checkpoints are written every DIFF['ckpt_every'] steps to checkpoints/diffusion.pt, so a Colab
disconnect only costs you the steps since the last checkpoint. Each checkpoint also saves a
figure of real vs generated beats per class to results/figures/diffusion_samples_step*.png -
look at these to judge progress (the loss alone is not very informative for diffusion models).
"""
import sys, time, copy, argparse
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import numpy as np
import pandas as pd
import torch
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

import config as C
from utils import set_seed, get_device, load_data
from diffusion_model import build_model, GaussianDiffusion, to_model_space, sample_class


def sample_figure(ema, diffusion, X_real, y_real, device, step):
    fig, axes = plt.subplots(2, C.NUM_CLASSES, figsize=(15, 4.5), sharey=True)
    rng = np.random.default_rng(0)
    for c in range(C.NUM_CLASSES):
        real = X_real[rng.choice(np.where(y_real == c)[0], 6)]
        fake = sample_class(ema, diffusion, c, 6, device, batch=6)
        for r in real:
            axes[0, c].plot(r, lw=0.8)
        for f in fake:
            axes[1, c].plot(f, lw=0.8)
        axes[0, c].set_title(f"{C.CLASS_NAMES[c]} - real")
        axes[1, c].set_title(f"{C.CLASS_NAMES[c]} - diffusion")
    fig.tight_layout()
    fig.savefig(C.FIG_DIR / f"diffusion_samples_step{step:06d}.png", dpi=150)
    plt.close(fig)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--fresh", action="store_true")
    args = ap.parse_args()
    cfg = C.DIFF
    set_seed(C.SEED)
    device = get_device()
    print("device:", device)

    d = load_data()
    X, y = d["X_train"], d["y_train"]
    rng = np.random.default_rng(C.SEED)
    idx_n = np.where(y == 0)[0]
    idx_n = rng.choice(idx_n, size=min(cfg["n_cap"], len(idx_n)), replace=False)
    idx = np.concatenate([idx_n, np.where(y != 0)[0]])
    X, y = X[idx], y[idx]
    counts = np.bincount(y, minlength=C.NUM_CLASSES)
    print("diffusion training counts:", dict(zip(C.CLASS_NAMES, counts.tolist())))

    # Sample classes with probability ~ count^0.5 so minority classes are seen more often
    w = counts[y].astype(np.float64) ** -0.5
    w_t = torch.as_tensor(w / w.sum(), dtype=torch.float32, device=device)
    Xm = torch.as_tensor(to_model_space(X), device=device)
    ym = torch.as_tensor(y, dtype=torch.long, device=device)

    model = build_model().to(device)
    ema = copy.deepcopy(model).eval()
    for p in ema.parameters():
        p.requires_grad_(False)
    opt = torch.optim.AdamW(model.parameters(), lr=cfg["lr"], weight_decay=0.0)
    diffusion = GaussianDiffusion(cfg["timesteps"], device)
    print(f"U-Net parameters: {sum(p.numel() for p in model.parameters()) / 1e6:.2f} M")

    ckpt_path = C.CKPT_DIR / "diffusion.pt"
    log_path = C.RESULTS_DIR / "diffusion_train_log.csv"
    start, log = 0, []
    if ckpt_path.exists() and not args.fresh:
        ck = torch.load(ckpt_path, map_location=device)
        model.load_state_dict(ck["model"]); ema.load_state_dict(ck["ema"]); opt.load_state_dict(ck["opt"])
        start = ck["step"]
        if log_path.exists():
            log = pd.read_csv(log_path).to_dict("records")
        print(f"resumed from step {start}")

    def save(step):
        torch.save({"model": model.state_dict(), "ema": ema.state_dict(), "opt": opt.state_dict(),
                    "step": step, "config": cfg}, ckpt_path)
        pd.DataFrame(log).to_csv(log_path, index=False)

    t0, running = time.time(), []
    for step in range(start, cfg["train_steps"]):
        model.train()
        bi = torch.multinomial(w_t, cfg["batch_size"], replacement=True)
        loss = diffusion.training_loss(model, Xm[bi], ym[bi], cfg["p_uncond"])
        for g in opt.param_groups:
            g["lr"] = cfg["lr"] * min(1.0, (step + 1) / cfg["warmup_steps"])
        opt.zero_grad()
        loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
        opt.step()
        with torch.no_grad():
            for pe, p in zip(ema.parameters(), model.parameters()):
                pe.mul_(cfg["ema_decay"]).add_(p.detach(), alpha=1 - cfg["ema_decay"])
        running.append(loss.item())

        if (step + 1) % cfg["log_every"] == 0:
            log.append({"step": step + 1, "loss": float(np.mean(running))})
            print(f"step {step + 1:6d}/{cfg['train_steps']}  loss {np.mean(running):.4f}  "
                  f"({(time.time() - t0) / 60:.1f} min)")
            running = []
        if (step + 1) % cfg["ckpt_every"] == 0 or step + 1 == cfg["train_steps"]:
            save(step + 1)
            sample_figure(ema, diffusion, d["X_train"], d["y_train"], device, step + 1)

    if log:
        df = pd.DataFrame(log)
        fig, ax = plt.subplots(figsize=(6, 3.5))
        ax.plot(df["step"], df["loss"]); ax.set_yscale("log")
        ax.set_xlabel("step"); ax.set_ylabel("noise-prediction MSE"); ax.set_title("Diffusion training loss")
        fig.tight_layout(); fig.savefig(C.FIG_DIR / "fig_diffusion_loss.png", dpi=200); plt.close(fig)
    print("done - checkpoint at", ckpt_path)


if __name__ == "__main__":
    main()