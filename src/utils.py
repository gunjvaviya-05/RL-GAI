"""Small shared helpers: seeding, device, data loading, JSON I/O."""
import sys, json, random
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import numpy as np
import torch
import config as C


def set_seed(seed: int):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


def get_device():
    if torch.cuda.is_available():
        return torch.device("cuda")
    if getattr(torch.backends, "mps", None) is not None and torch.backends.mps.is_available():
        return torch.device("mps")
    return torch.device("cpu")


def load_data():
    """Returns dict with X_train, y_train, X_val, y_val, X_test, y_test (numpy)."""
    p = C.DATA_DIR / "processed.npz"
    if not p.exists():
        raise FileNotFoundError("data/processed.npz not found - run `python src/data_prep.py` first.")
    d = np.load(p)
    return {k: d[k] for k in d.files}


def load_raw_pool():
    """All generated beats: dict with X (n,187), y (n,), w (n,) guidance weight used."""
    p = C.DATA_DIR / "synthetic_pool_raw.npz"
    if not p.exists():
        raise FileNotFoundError("data/synthetic_pool_raw.npz not found - run `python src/generate_pool.py` first.")
    d = np.load(p)
    return {k: d[k] for k in d.files}


def load_tiered_pool():
    """Plausible synthetic beats with fidelity scores: dict with X, y, w, dtw, nn, tier (0=hi,1=mid,2=lo)."""
    p = C.DATA_DIR / "synthetic_pool_tiered.npz"
    if not p.exists():
        raise FileNotFoundError("data/synthetic_pool_tiered.npz not found - run `python src/score_fidelity.py` first.")
    d = np.load(p)
    return {k: d[k] for k in d.files}


def pool_by_class_tier(pool):
    """{(class, tier): array of beats} from a tiered pool."""
    out = {}
    for c in np.unique(pool["y"]):
        for t in range(len(C.FIDELITY["tiers"])):
            m = (pool["y"] == c) & (pool["tier"] == t)
            if m.any():
                out[(int(c), t)] = pool["X"][m]
    return out


def results_dir(arch):
    d = C.RESULTS_DIR / arch
    d.mkdir(parents=True, exist_ok=True)
    return d


def _to_builtin(o):
    if isinstance(o, (np.integer,)):
        return int(o)
    if isinstance(o, (np.floating,)):
        return float(o)
    if isinstance(o, np.ndarray):
        return o.tolist()
    raise TypeError(type(o))


def save_json(obj, path):
    with open(path, "w") as f:
        json.dump(obj, f, indent=2, default=_to_builtin)


def load_json(path):
    with open(path) as f:
        return json.load(f)
