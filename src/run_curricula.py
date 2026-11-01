"""
STAGE 6 - Run the learned curriculum and its controls with the SAME budget, then test.

Every curriculum starts from the same baseline classifier and runs `episode_len` rounds:
  curriculum_rl          trained policy, greedy action each round                  <- ours
  curriculum_random      random (class, tier) action each round
  curriculum_uniform     every minority class, all tiers, every round
  curriculum_uniform_hi  every minority class, high-fidelity tier only, every round
  curriculum_uniform_lo  every minority class, low-fidelity tier only, every round
  curriculum_none        fine-tune on real data only (isolates "more training" from "synthetic data")

    python src/run_curricula.py                     # CNN: the classifier the agent was trained with
    python src/run_curricula.py --arch transformer  # architecture transfer: same policy, new classifier
"""
import sys, argparse
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import numpy as np
import torch

import config as C
from utils import set_seed, get_device, load_data, save_json, results_dir
from classifier_model import predict, compute_metrics
from rl_environment import ACTIONS, fixed_mix
from train_rl_agent import Policy, build_env


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--arch", default="cnn", choices=C.ARCHS)
    args = ap.parse_args()
    device = get_device()
    d = load_data()
    env = build_env(device, C.SEED, arch=args.arch)
    policy = Policy(env.observation_space.shape[0], env.action_space.n, C.RL["hidden"])
    policy.load_state_dict(torch.load(C.CKPT_DIR / "rl_policy.pt", map_location="cpu", weights_only=False)["policy"])
    policy.eval()

    def act(i):
        return ACTIONS[i][1], ACTIONS[i][0]

    curricula = {
        "curriculum_rl": lambda obs, rng: act(int(policy(torch.as_tensor(obs)).probs.argmax())),
        "curriculum_random": lambda obs, rng: act(int(rng.integers(len(ACTIONS)))),
        "curriculum_uniform": lambda obs, rng: (fixed_mix([0, 1, 2]), "uniform"),
        "curriculum_uniform_hi": lambda obs, rng: (fixed_mix([0]), "uniform-hi"),
        "curriculum_uniform_lo": lambda obs, rng: (fixed_mix([2]), "uniform-lo"),
        "curriculum_none": lambda obs, rng: ({}, "none"),
    }
    for name, choose in curricula.items():
        runs = []
        for seed in C.EVAL_SEEDS:
            set_seed(seed)
            rng = np.random.default_rng(seed)
            obs, info = env.reset(seed=10_000 + seed)     # seeds never seen during RL training
            acts, done = [], False
            while not done:
                mix, label = choose(obs, rng)
                obs, _, done, _, info = env.step_mix(mix, label)
                acts.append(label)
            m = compute_metrics(d["y_test"], predict(env.model, d["X_test"], device))
            m["seed"], m["actions"], m["val_macro_f1_end"] = seed, acts, info["macro_f1"]
            runs.append(m)
            print(f"[{args.arch} | {name}] seed {seed}  test macro-F1 {m['macro_f1']:.4f}  actions: {' '.join(acts)}")
        save_json({"method": name, "arch": args.arch, "runs": runs}, results_dir(args.arch) / f"{name}.json")
        f1s = [r["macro_f1"] for r in runs]
        print(f"{name} ({args.arch}): {np.mean(f1s):.4f} +- {np.std(f1s):.4f}\n")


if __name__ == "__main__":
    main()