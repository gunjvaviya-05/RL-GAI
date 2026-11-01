"""
Fidelity metrics: how close are generated beats to real ones?

Per-beat (used to score and tier every synthetic beat):
  dtw_to_template   DTW distance from each beat to ONE class template (batched, Sakoe-Chiba band)
  dtw_to_templates  distance to the NEAREST of SEVERAL templates - this is the one we use. AAMI
                    classes such as V contain several different beat shapes, so a single medoid
                    template sits between them and represents none of them well.
  nn_dist           Euclidean distance from each beat to its nearest real training beat

Shape realism (are the generated beats too smooth?):
  roughness         mean absolute sample-to-sample change; real ECG has fine detail that an
                    over-smoothed generator loses
  hf_power_ratio    share of the beat's power above half the Nyquist frequency
  smoothness_stats  both of the above, synthetic vs real, as a ratio (1.0 = same texture as real)

Set-level (used to report generator quality):
  wang_metrics      ED, DTW, PCC between the AVERAGE synthetic and AVERAGE real beat, and KLD between
                    amplitude histograms - the four metrics of Wang et al. (CinC 2024), so our numbers
                    can be read next to theirs. They only compare averages, so they cannot detect
                    lack of diversity; that is why MMD, memorisation and TSTR are reported too.
  mmd_rbf           Maximum Mean Discrepancy with an RBF kernel (median-heuristic bandwidth)
"""
import sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import numpy as np
import torch
from sklearn.metrics.pairwise import euclidean_distances


def dtw_to_template(X, template, window=10, chunk=20_000):
    """DTW (absolute-difference cost) from every row of X (B, n) to one template (n,). Vectorised over B."""
    X = np.asarray(X, dtype=np.float64)
    template = np.asarray(template, dtype=np.float64)
    out = []
    for s in range(0, len(X), chunk):
        Xb = X[s:s + chunk]
        B, n = Xb.shape
        prev = np.full((B, n + 1), np.inf)
        prev[:, 0] = 0.0
        for i in range(1, n + 1):
            cur = np.full((B, n + 1), np.inf)
            lo, hi = max(1, i - window), min(n, i + window)
            cost = np.abs(Xb[:, i - 1][:, None] - template[lo - 1:hi][None, :])
            for k, j in enumerate(range(lo, hi + 1)):
                cur[:, j] = cost[:, k] + np.minimum(np.minimum(prev[:, j], cur[:, j - 1]), prev[:, j - 1])
            prev = cur
        out.append(prev[:, n])
    return np.concatenate(out)


def medoids(X, k=3, max_n=500, seed=0):
    """k templates for one class: cluster the real beats, return the medoid of each cluster.
    Scoring a generated beat against the NEAREST of these is fairer than one global medoid."""
    from sklearn.cluster import KMeans
    rng = np.random.default_rng(seed)
    if len(X) > max_n:
        X = X[rng.choice(len(X), max_n, replace=False)]
    k = max(1, min(k, len(X)))
    if k == 1:
        return medoid(X, max_n, seed)[None]
    labels = KMeans(n_clusters=k, n_init=10, random_state=seed).fit_predict(X)
    out = []
    for c in range(k):
        Xc = X[labels == c]
        if len(Xc) == 0:
            continue
        d = euclidean_distances(Xc, Xc)
        out.append(Xc[d.sum(1).argmin()])
    return np.array(out)


def dtw_to_templates(X, templates, window=10):
    """Distance to the NEAREST template. Returns (distance, index of matched template)."""
    D = np.stack([dtw_to_template(X, t, window) for t in np.atleast_2d(templates)])
    return D.min(0), D.argmin(0)


def roughness(X):
    """Mean absolute change between neighbouring samples, per beat."""
    return np.abs(np.diff(np.asarray(X, dtype=np.float64), axis=1)).mean(1)


def hf_power_ratio(X, cutoff_frac=0.5):
    """Share of spectral power above cutoff_frac * Nyquist, per beat."""
    X = np.asarray(X, dtype=np.float64)
    P = np.abs(np.fft.rfft(X - X.mean(1, keepdims=True), axis=1)) ** 2
    k = int(cutoff_frac * P.shape[1])
    return P[:, k:].sum(1) / np.clip(P.sum(1), 1e-12, None)


def smoothness_stats(real, syn):
    """Is the generated fine detail like the real fine detail? Ratios of 1.0 = identical."""
    rr, rs = roughness(real).mean(), roughness(syn).mean()
    hr, hs = hf_power_ratio(real).mean(), hf_power_ratio(syn).mean()
    return {"roughness_real": float(rr), "roughness_syn": float(rs),
            "roughness_ratio": float(rs / max(rr, 1e-12)),
            "hf_power_real": float(hr), "hf_power_syn": float(hs),
            "hf_power_ratio_syn_over_real": float(hs / max(hr, 1e-12))}


def medoid(X, max_n=500, seed=0):
    rng = np.random.default_rng(seed)
    if len(X) > max_n:
        X = X[rng.choice(len(X), max_n, replace=False)]
    d = euclidean_distances(X, X)
    return X[d.sum(1).argmin()]


@torch.no_grad()
def nn_dist(Q, R, device=None, chunk=1024, exclude_self=False):
    """Distance from each row of Q to its nearest row of R (GPU if available)."""
    device = device or ("cuda" if torch.cuda.is_available() else "cpu")
    Rt = torch.as_tensor(R, dtype=torch.float32, device=device)
    out = []
    for s in range(0, len(Q), chunk):
        q = torch.as_tensor(Q[s:s + chunk], dtype=torch.float32, device=device)
        d = torch.cdist(q, Rt)
        if exclude_self:
            d[d < 1e-8] = float("inf")
        out.append(d.min(1).values.cpu().numpy())
    return np.concatenate(out)


def mmd_rbf(X, Y):
    Z = np.vstack([X, Y])
    d2 = euclidean_distances(Z, Z, squared=True)
    sigma2 = np.median(d2[d2 > 0])
    K = np.exp(-d2 / sigma2)
    n = len(X)
    return float(K[:n, :n].mean() + K[n:, n:].mean() - 2 * K[:n, n:].mean())


def wang_metrics(real, syn, window=10, bins=50):
    mr, ms = real.mean(0), syn.mean(0)
    ed = float(np.linalg.norm(mr - ms))
    dtw = float(dtw_to_template(ms[None], mr, window)[0])
    pcc = float(np.corrcoef(mr, ms)[0, 1])
    edges = np.linspace(0, 1, bins + 1)
    p = np.histogram(real.ravel(), edges)[0].astype(float) + 1e-6
    q = np.histogram(syn.ravel(), edges)[0].astype(float) + 1e-6
    p, q = p / p.sum(), q / q.sum()
    kld = float(np.sum(p * np.log(p / q)))
    return {"ED": ed, "DTW": dtw, "PCC": pcc, "KLD": kld}