"""
The MDP for the fidelity-aware curriculum controller, as a Gymnasium environment.

Episode    start from the baseline classifier (checkpoints/clf_baseline_<arch>.pt) and run
           `episode_len` curriculum rounds.
State      per-class F1 on the reward-validation set (5 values) + fraction of the episode elapsed
Action     13 discrete choices: "none", or one (class, fidelity tier) pair
              class in {S, V, F, Q}  x  tier in {hi, mid, lo}
           e.g. "F-lo" = this round, add diverse (low-fidelity but plausible) fusion beats
Transition fine-tune the classifier for one pass over `real_per_round` random REAL training beats
           (still imbalanced) + `synth_per_round` synthetic beats of the chosen class and tier
Reward     100 * (macro-F1_after - macro-F1_before) - volume_penalty * (fraction of synthetic budget used)
           Rewards telescope: an episode's return = final macro-F1 gain - total data cost.

The reward-validation set = all minority beats of the validation split + `reward_val_cap_N`
Normal beats. The official TEST set is never used here.

Control curricula (uniform, fixed-tier) call `step_mix` with a fixed mix instead of an action.
"""
import sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import numpy as np
import torch
import gymnasium as gym
from gymnasium import spaces

import config as C
from classifier_model import build_classifier, train_one_pass, predict, per_class_f1

TIERS = C.FIDELITY["tiers"]
# each action = (name, {(class, tier): share of the synthetic budget})
ACTIONS = [("none", {})] + [(f"{C.CLASS_NAMES[c]}-{TIERS[t]}", {(c, t): 1.0})
                            for c in C.MINORITY_CLASSES for t in range(len(TIERS))]
ACTION_NAMES = [a[0] for a in ACTIONS]


def fixed_mix(tiers):
    """Equal share of every minority class, spread over the given tiers (used by control curricula)."""
    keys = [(c, t) for c in C.MINORITY_CLASSES for t in tiers]
    return {k: 1.0 / len(keys) for k in keys}


class CurriculumEnv(gym.Env):
    metadata = {"render_modes": []}

    def __init__(self, data, pool_ct, base_state_dict, device, arch="cnn", seed=0):
        """pool_ct: {(class, tier): array of synthetic beats} (utils.pool_by_class_tier)."""
        super().__init__()
        self.cfg = C.RL
        self.device = device
        self.pool = pool_ct
        self.base_state = {k: v.clone() for k, v in base_state_dict.items()}
        self.X_real, self.y_real = data["X_train"], data["y_train"]
        self.rng = np.random.default_rng(seed)

        yv = data["y_val"]
        keep_n = self.rng.choice(np.where(yv == 0)[0], min(self.cfg["reward_val_cap_N"], (yv == 0).sum()),
                                 replace=False)
        idx = np.concatenate([keep_n, np.where(yv != 0)[0]])
        self.X_rv, self.y_rv = data["X_val"][idx], yv[idx]

        self.model = build_classifier(arch).to(device)
        self.observation_space = spaces.Box(0.0, 1.0, shape=(C.NUM_CLASSES + 1,), dtype=np.float32)
        self.action_space = spaces.Discrete(len(ACTIONS))

    def _evaluate(self):
        f1 = per_class_f1(self.y_rv, predict(self.model, self.X_rv, self.device))
        return f1, float(f1.mean())

    def _obs(self):
        return np.append(self.f1, self.t / self.cfg["episode_len"]).astype(np.float32)

    def reset(self, seed=None, options=None):
        super().reset(seed=seed)
        if seed is not None:
            self.rng = np.random.default_rng(seed)
        self.model.load_state_dict(self.base_state)
        self.opt = torch.optim.Adam(self.model.parameters(), lr=self.cfg["ft_lr"])
        self.t = 0
        self.f1, self.macro = self._evaluate()
        return self._obs(), {"macro_f1": self.macro}

    def _synthetic_batch(self, mix):
        mix = {k: v for k, v in mix.items() if k in self.pool}
        if not mix:
            return np.zeros((0, C.SIGNAL_LEN), np.float32), np.zeros(0, np.int64)
        keys = list(mix)
        shares = np.array([mix[k] for k in keys]); shares = shares / shares.sum()
        n_per = self.rng.multinomial(self.cfg["synth_per_round"], shares)
        Xs, ys = [], []
        for (c, t), n in zip(keys, n_per):
            src = self.pool[(c, t)]
            Xs.append(src[self.rng.choice(len(src), n, replace=len(src) < n)])
            ys.append(np.full(n, c))
        return np.vstack(Xs), np.concatenate(ys)

    def step_mix(self, mix, name="mix"):
        ridx = self.rng.choice(len(self.y_real), self.cfg["real_per_round"], replace=False)
        Xs, ys = self._synthetic_batch(mix)
        X = np.vstack([self.X_real[ridx], Xs]).astype(np.float32)
        y = np.concatenate([self.y_real[ridx], ys])
        train_one_pass(self.model, self.opt, X, y, self.device, self.cfg["ft_batch"])

        prev = self.macro
        self.f1, self.macro = self._evaluate()
        self.t += 1
        used = len(ys) / self.cfg["synth_per_round"]
        reward = 100.0 * (self.macro - prev) - self.cfg["volume_penalty"] * used
        terminated = self.t >= self.cfg["episode_len"]
        info = {"macro_f1": self.macro, "action": name, "per_class_f1": self.f1.tolist()}
        return self._obs(), float(reward), terminated, False, info

    def step(self, action):
        name, mix = ACTIONS[int(action)]
        return self.step_mix(mix, name)