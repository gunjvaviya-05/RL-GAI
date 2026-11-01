"""
Central configuration for the whole project.
Every script imports this file, so change hyper-parameters HERE, not inside scripts.

Environment variables
  SMOKE=1          tiny version of every stage (seconds) to check the installation end to end
  ECG_RAW_DIR=...  folder that contains mitbih_train.csv / mitbih_test.csv (default: data/)
"""
import os
from pathlib import Path

ROOT = Path(__file__).resolve().parent
DATA_DIR = ROOT / "data"                                   # writable: processed data + synthetic pools
RAW_DIR = Path(os.environ.get("ECG_RAW_DIR", DATA_DIR))    # where the Kaggle CSVs are
CKPT_DIR = ROOT / "checkpoints"
RESULTS_DIR = ROOT / "results"
FIG_DIR = RESULTS_DIR / "figures"
for _d in (DATA_DIR, CKPT_DIR, RESULTS_DIR, FIG_DIR):
    _d.mkdir(parents=True, exist_ok=True)

SMOKE = os.environ.get("SMOKE", "0") == "1"

# ---------------------------------------------------------------- data
CLASS_NAMES = ["N", "S", "V", "F", "Q"]   # AAMI: Normal, Supraventricular, Ventricular, Fusion, Unknown/paced
NUM_CLASSES = 5
SIGNAL_LEN = 187
PAD_LEN = 192               # diffusion U-Net needs a length divisible by 8
MINORITY_CLASSES = [1, 2, 3, 4]
SEED = 42
VAL_FRACTION = 0.15
AUG_TARGET = 10_000         # static baselines top every minority class up to this count

# ---------------------------------------------------------------- classifiers
ARCHS = ["cnn", "transformer"]   # cnn = inside the RL loop; transformer = architecture-transfer test
CLF = dict(epochs=15, batch_size=256, lr=1e-3, weight_decay=1e-4, patience=4)
TRANSFORMER = dict(d_model=64, heads=4, ff_dim=128, layers=2, dropout=0.1, patch=2)

# ---------------------------------------------------------------- diffusion model
DIFF = dict(
    timesteps=1000, base_channels=64, channel_mults=(1, 2, 4), emb_dim=256, dropout=0.1,
    p_uncond=0.1,            # label dropout for classifier-free guidance
    
    lr=2e-4, batch_size=16, train_steps=40_000, warmup_steps=500, ema_decay=0.999,
    n_cap=20_000,            # cap Normal beats so the model does not only learn N
    log_every=100, ckpt_every=500,

    # Sampling. Generated beats come out SMOOTHER than real ones if you sample too coarsely.
    # We measured roughness (mean |sample-to-sample change|) of generated beats against real ones:
    #    50 steps -> 79-85% of real roughness | 100 steps -> 86-88% | 200 steps -> 87-91%
    # and eta > 0 made beats SMOOTHER, not rougher. So: more steps, eta = 0.
    ddim_steps=100,          # 200 gets slightly closer to real texture at 2x generation time
    sample_eta=0.0,          # 0 = deterministic DDIM. Kept configurable for the ablation.
)
# The pool is generated at several guidance weights: low w = diverse, high w = prototypical
POOL = dict(guidance_levels=[0.0, 1.0, 3.0], per_class_per_w=4000, classes=[0, 1, 2, 3, 4], batch=1000)

# ---------------------------------------------------------------- fidelity scoring & tiers
FIDELITY = dict(
    dtw_window=10,           # Sakoe-Chiba band for DTW
    n_templates=3,           # templates per class (classes like V contain several beat shapes)
    template_n=500,          # real beats used to find the templates
    plausibility_pct=99,     # drop synthetic beats farther from real data than 99% of held-out real beats
    plausibility_slack=1.25, # tolerance multiplier on that threshold (1.0 = strict)
    min_keep_frac=0.05,      # safety net: always keep at least this share (warns loudly if triggered)
    tiers=["hi", "mid", "lo"],   # tertiles of DTW-to-template: hi = closest to real prototype
)

# ---------------------------------------------------------------- RL curriculum controller
RL = dict(
    episode_len=12, n_episodes=200,
    real_per_round=8192, synth_per_round=1024,
    ft_lr=1e-4, ft_batch=256,
    reward_val_cap_N=2000, volume_penalty=0.02,
    policy_lr=1e-3, gamma=1.0, entropy_coef=0.01, hidden=64, baseline_momentum=0.9,
    ckpt_every=25,
)
EVAL_SEEDS = [0, 1, 2]
SYNTH_EVAL = dict(n_mmd=1000, tstr_per_class=4000, tstr_epochs=10, kld_bins=50)

# ---------------------------------------------------------------- smoke-test overrides
if SMOKE:
    AUG_TARGET = 300
    CLF.update(epochs=1, patience=1)
    TRANSFORMER.update(layers=1)
    DIFF.update(base_channels=16, emb_dim=64, timesteps=100, train_steps=20, warmup_steps=5,
                n_cap=1000, log_every=5, ckpt_every=10, ddim_steps=4, batch_size=32)
    POOL.update(per_class_per_w=60, batch=60)
    FIDELITY.update(template_n=50, n_templates=2)
    RL.update(episode_len=3, n_episodes=4, real_per_round=256, synth_per_round=64,
              reward_val_cap_N=200, ckpt_every=2)
    EVAL_SEEDS = [0]
    SYNTH_EVAL.update(n_mmd=60, tstr_per_class=60, tstr_epochs=1)
