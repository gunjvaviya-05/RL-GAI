
import argparse
import sys
from pathlib import Path

import numpy as np
import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import config as C
from utils import get_device, set_seed
from diffusion_model import GaussianDiffusion, load_ema_model, sample_class


def save_pool(path, X, y, w):
    """Atomically save the generated synthetic ECG pool."""
    tmp_path = path.with_name(path.stem + ".tmp.npz")
    np.savez_compressed(
        tmp_path,
        X=np.asarray(X, dtype=np.float32),
        y=np.asarray(y, dtype=np.int64),
        w=np.asarray(w, dtype=np.float32),
    )
    tmp_path.replace(path)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "--test", action="store_true",
        help="Test sampling on a few beats without changing the official pool."
    )
    parser.add_argument(
        "--batch", type=int, default=16,
        help="Sampling batch size; keep small for a 4 GB GPU."
    )
    parser.add_argument(
        "--per-class", type=int, default=None,
        help="Target number per class and guidance level; defaults to config."
    )
    parser.add_argument(
        "--steps", type=int, default=None,
        help="DDIM sampling steps; defaults to the diffusion config."
    )
    args = parser.parse_args()

    if args.batch < 1:
        parser.error("--batch must be at least 1")

    set_seed(C.SEED)
    device = get_device()
    print("Device:", device)
    print("Test mode:", args.test)

    steps = args.steps or C.DIFF["ddim_steps"]
    target = args.per_class or C.POOL["per_class_per_w"]

    if steps < 1 or steps > C.DIFF["timesteps"]:
        parser.error("--steps must be between 1 and DIFF['timesteps']")
    if target < 1:
        parser.error("--per-class must be at least 1")

    classes = C.POOL["classes"]
    guidance_levels = C.POOL["guidance_levels"]

    print("Classes:", {c: C.CLASS_NAMES[c] for c in classes})
    print("Guidance levels:", guidance_levels)
    print("Target per class/guidance:", 2 if args.test else target)
    print("DDIM steps:", 4 if args.test else steps)
    print("Sampling batch:", args.batch)

    model = load_ema_model(device)
    diffusion = GaussianDiffusion(C.DIFF["timesteps"], device)
    model.eval()

    output = C.DATA_DIR / "synthetic_pool_raw.npz"

    if args.test:
        # Test the full class/guidance loop without saving to the official pool.
        for c in classes:
            for guidance in guidance_levels:
                generated = sample_class(
                    model, diffusion, c, 2, device,
                    steps=min(4, C.DIFF["timesteps"]),
                    guidance=float(guidance),
                    batch=min(args.batch, 2),
                    eta=0.0,
                )
                print(
                    f"Test {C.CLASS_NAMES[c]} guidance={guidance}: "
                    f"shape={generated.shape}, "
                    f"range=({generated.min():.3f}, {generated.max():.3f})"
                )
        print("Sampling test passed. Official pool was not changed.")
        return

    # Load a previously saved pool to allow safe continuation after interruption.
    if output.exists():
        with np.load(output) as existing:
            X_parts = [existing["X"].copy()]
            y_parts = [existing["y"].copy()]
            w_parts = [existing["w"].copy()]
        print("Existing pool found; checking completed combinations.")
    else:
        X_parts, y_parts, w_parts = [], [], []

    for c in classes:
        for guidance in guidance_levels:
            if X_parts:
                X_current = np.concatenate(X_parts, axis=0)
                y_current = np.concatenate(y_parts, axis=0)
                w_current = np.concatenate(w_parts, axis=0)

                matches = (
                    (y_current == c)
                    & np.isclose(w_current, float(guidance))
                )
                already = int(matches.sum())
            else:
                already = 0

            if already >= target:
                print(
                    f"Skipping {C.CLASS_NAMES[c]}, guidance={guidance}: "
                    f"{already} already saved."
                )
                continue

            remaining = target - already
            print(
                f"\nGenerating {C.CLASS_NAMES[c]}, guidance={guidance}: "
                f"{remaining} beats remaining."
            )

            generated = sample_class(
                model,
                diffusion,
                int(c),
                remaining,
                device,
                steps=steps,
                guidance=float(guidance),
                batch=args.batch,
                eta=C.DIFF.get("sample_eta", 0.0),
            )

            if generated.shape != (remaining, C.SIGNAL_LEN):
                raise RuntimeError(
                    f"Unexpected generated shape: {generated.shape}"
                )
            if not np.isfinite(generated).all():
                raise RuntimeError("Generated signals contain NaN or infinity.")

            X_parts.append(generated.astype(np.float32))
            y_parts.append(np.full(remaining, c, dtype=np.int64))
            w_parts.append(np.full(remaining, guidance, dtype=np.float32))

            X_all = np.concatenate(X_parts, axis=0)
            y_all = np.concatenate(y_parts, axis=0)
            w_all = np.concatenate(w_parts, axis=0)

            save_pool(output, X_all, y_all, w_all)

            print(
                f"Saved {len(X_all)} total beats to {output}\n"
                f"Current signal shape: {X_all.shape}"
            )

    print("\nGeneration stage finished.")
    print("Pool:", output)

    with np.load(output) as pool:
        X, y, w = pool["X"], pool["y"], pool["w"]
        print("X shape:", X.shape)
        print("y shape:", y.shape)
        print("w shape:", w.shape)
        print("Signal range:", float(X.min()), "to", float(X.max()))

        for c in classes:
            for guidance in guidance_levels:
                count = int(
                    ((y == c) & np.isclose(w, float(guidance))).sum()
                )
                print(
                    f"{C.CLASS_NAMES[c]} | guidance={guidance}: {count}"
                )

    expected = len(classes) * len(guidance_levels) * target
    if len(X) < expected:
        print(
            f"WARNING: pool contains {len(X)} beats; "
            f"the configured target is {expected}."
        )


if __name__ == "__main__":
    main()
