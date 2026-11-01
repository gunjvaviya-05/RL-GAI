"""
Class-conditional 1D denoising diffusion model for single ECG heartbeats.

  * DDPM training objective (Ho et al., 2020): predict the added noise eps, MSE loss.
  * Cosine noise schedule (Nichol & Dhariwal, 2021).
  * 1D U-Net with residual blocks, GroupNorm, sinusoidal time embedding, a class embedding
    added to the time embedding, and self-attention at the lowest resolution.
  * Classifier-free guidance (Ho & Salimans, 2022): during training the label is replaced
    by a "null" token with probability p_uncond; at sampling time
        eps = (1 + w) * eps(x, t, y) - w * eps(x, t, null)
  * DDIM sampler (Song et al., 2021): DIFF["ddim_steps"] deterministic steps instead of 1000.

Signals live in [0, 1] in the dataset; the model works in [-1, 1] on length 192 (padded).
"""
import sys, math
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

import config as C

NULL_LABEL = C.NUM_CLASSES   # index of the "no class" token used for classifier-free guidance


# ------------------------------------------------------------------ data <-> model space
def to_model_space(X):
    """(N, 187) in [0,1]  ->  (N, 1, 192) in [-1,1]; padding value -1 == 0 in data space."""
    X = 2.0 * np.asarray(X, dtype=np.float32) - 1.0
    pad = np.full((len(X), C.PAD_LEN - C.SIGNAL_LEN), -1.0, dtype=np.float32)
    return np.concatenate([X, pad], axis=1)[:, None, :]


def from_model_space(x):
    """(N, 1, 192) tensor in [-1,1]  ->  (N, 187) numpy in [0,1]."""
    x = x[:, 0, :C.SIGNAL_LEN].detach().cpu().numpy()
    return np.clip((x + 1.0) / 2.0, 0.0, 1.0).astype(np.float32)


# ------------------------------------------------------------------ network
def cosine_beta_schedule(T, s=0.008):
    x = torch.linspace(0, T, T + 1, dtype=torch.float64)
    ac = torch.cos(((x / T) + s) / (1 + s) * math.pi * 0.5) ** 2
    ac = ac / ac[0]
    betas = 1 - (ac[1:] / ac[:-1])
    return betas.clamp(1e-8, 0.999).float()


class SinusoidalPosEmb(nn.Module):
    def __init__(self, dim):
        super().__init__()
        self.dim = dim

    def forward(self, t):
        half = self.dim // 2
        freq = torch.exp(-math.log(10000) * torch.arange(half, device=t.device) / (half - 1))
        a = t.float()[:, None] * freq[None]
        return torch.cat([a.sin(), a.cos()], dim=-1)


class ResBlock1D(nn.Module):
    def __init__(self, cin, cout, emb_dim, dropout=0.0, groups=8):
        super().__init__()
        self.n1 = nn.GroupNorm(groups, cin)
        self.c1 = nn.Conv1d(cin, cout, 3, padding=1)
        self.emb = nn.Linear(emb_dim, cout)
        self.n2 = nn.GroupNorm(groups, cout)
        self.drop = nn.Dropout(dropout)
        self.c2 = nn.Conv1d(cout, cout, 3, padding=1)
        self.skip = nn.Conv1d(cin, cout, 1) if cin != cout else nn.Identity()

    def forward(self, x, e):
        h = self.c1(F.silu(self.n1(x)))
        h = h + self.emb(F.silu(e))[:, :, None]
        h = self.c2(self.drop(F.silu(self.n2(h))))
        return h + self.skip(x)


class AttnBlock1D(nn.Module):
    def __init__(self, ch, heads=4):
        super().__init__()
        self.heads = heads
        self.norm = nn.GroupNorm(8, ch)
        self.qkv = nn.Conv1d(ch, ch * 3, 1)
        self.proj = nn.Conv1d(ch, ch, 1)

    def forward(self, x):
        B, Ch, L = x.shape
        q, k, v = self.qkv(self.norm(x)).chunk(3, dim=1)
        q, k, v = [t.reshape(B, self.heads, Ch // self.heads, L).transpose(-1, -2) for t in (q, k, v)]
        out = F.scaled_dot_product_attention(q, k, v)             # (B, heads, L, d)
        out = out.transpose(-1, -2).reshape(B, Ch, L)
        return x + self.proj(out)


class UNet1D(nn.Module):
    def __init__(self, base=64, mults=(1, 2, 4), emb_dim=256, num_classes=C.NUM_CLASSES, dropout=0.1):
        super().__init__()
        chs = [base * m for m in mults]
        self.time_mlp = nn.Sequential(SinusoidalPosEmb(base), nn.Linear(base, emb_dim), nn.SiLU(),
                                      nn.Linear(emb_dim, emb_dim))
        self.class_emb = nn.Embedding(num_classes + 1, emb_dim)   # +1 = null token
        self.init = nn.Conv1d(1, chs[0], 3, padding=1)

        self.downs = nn.ModuleList()
        cin = chs[0]
        for i, ch in enumerate(chs):
            down = nn.Conv1d(ch, ch, 4, stride=2, padding=1) if i < len(chs) - 1 else nn.Identity()
            self.downs.append(nn.ModuleList([ResBlock1D(cin, ch, emb_dim, dropout),
                                             ResBlock1D(ch, ch, emb_dim, dropout), down]))
            cin = ch

        self.mid1 = ResBlock1D(cin, cin, emb_dim, dropout)
        self.mid_attn = AttnBlock1D(cin)
        self.mid2 = ResBlock1D(cin, cin, emb_dim, dropout)

        self.ups = nn.ModuleList()
        for i in reversed(range(len(chs))):
            ch = chs[i]
            up = nn.Sequential(nn.Upsample(scale_factor=2, mode="nearest"),
                               nn.Conv1d(ch, ch, 3, padding=1)) if i > 0 else nn.Identity()
            self.ups.append(nn.ModuleList([ResBlock1D(cin + ch, ch, emb_dim, dropout),
                                           ResBlock1D(ch, ch, emb_dim, dropout), up]))
            cin = ch
        self.out = nn.Sequential(nn.GroupNorm(8, chs[0]), nn.SiLU(), nn.Conv1d(chs[0], 1, 3, padding=1))

    def forward(self, x, t, y):
        e = self.time_mlp(t) + self.class_emb(y)
        h = self.init(x)
        skips = []
        for r1, r2, down in self.downs:
            h = r2(r1(h, e), e)
            skips.append(h)
            h = down(h)
        h = self.mid2(self.mid_attn(self.mid1(h, e)), e)
        for r1, r2, up in self.ups:
            h = torch.cat([h, skips.pop()], dim=1)
            h = up(r2(r1(h, e), e))
        return self.out(h)


def build_model():
    d = C.DIFF
    return UNet1D(base=d["base_channels"], mults=d["channel_mults"], emb_dim=d["emb_dim"], dropout=d["dropout"])


# ------------------------------------------------------------------ diffusion process
class GaussianDiffusion:
    def __init__(self, T, device):
        self.T = T
        betas = cosine_beta_schedule(T).to(device)
        self.ac = torch.cumprod(1.0 - betas, dim=0)            # alpha-bar_t
        self.sqrt_ac = self.ac.sqrt()
        self.sqrt_1mac = (1.0 - self.ac).sqrt()

    def q_sample(self, x0, t, noise):
        return self.sqrt_ac[t][:, None, None] * x0 + self.sqrt_1mac[t][:, None, None] * noise

    def training_loss(self, model, x0, y, p_uncond):
        B = x0.shape[0]
        t = torch.randint(0, self.T, (B,), device=x0.device)
        noise = torch.randn_like(x0)
        xt = self.q_sample(x0, t, noise)
        drop = torch.rand(B, device=x0.device) < p_uncond
        y = torch.where(drop, torch.full_like(y, NULL_LABEL), y)
        return F.mse_loss(model(xt, t, y), noise)

    @torch.no_grad()
    def ddim_sample(self, model, y, steps, guidance, length=C.PAD_LEN, eta=0.0):
        model.eval()
        B, dev = y.shape[0], y.device
        x = torch.randn(B, 1, length, device=dev)
        ts = torch.linspace(self.T - 1, 0, steps, device=dev).round().long()
        y_null = torch.full_like(y, NULL_LABEL)
        for i in range(steps):
            t = ts[i]
            tt = t.repeat(B)
            if guidance > 0:
                eps_c, eps_u = model(torch.cat([x, x]), torch.cat([tt, tt]), torch.cat([y, y_null])).chunk(2)
                eps = (1 + guidance) * eps_c - guidance * eps_u
            else:
                eps = model(x, tt, y)
            a_t = self.ac[t]
            a_prev = self.ac[ts[i + 1]] if i + 1 < steps else torch.tensor(1.0, device=dev)
            x0 = ((x - (1 - a_t).sqrt() * eps) / a_t.sqrt()).clamp(-1, 1)
            eps = (x - a_t.sqrt() * x0) / (1 - a_t).sqrt()          # keep eps consistent with clipped x0
            sigma = eta * ((1 - a_prev) / (1 - a_t) * (1 - a_t / a_prev)).clamp(min=0).sqrt()
            x = a_prev.sqrt() * x0 + (1 - a_prev - sigma ** 2).clamp(min=0).sqrt() * eps
            if eta > 0 and i + 1 < steps:
                x = x + sigma * torch.randn_like(x)
        return x


def load_ema_model(device, path=None):
    path = path or (C.CKPT_DIR / "diffusion.pt")
    if not Path(path).exists():
        raise FileNotFoundError(f"{path} not found - run `python src/train_diffusion.py` first.")
    ckpt = torch.load(path, map_location=device)
    model = build_model().to(device)
    model.load_state_dict(ckpt["ema"])
    model.eval()
    return model


@torch.no_grad()
def sample_class(model, diffusion, cls, n, device, steps=None, guidance=None, batch=1000, eta=None):
    """Generate n beats of class `cls`, returned as numpy (n, 187) in data space.

    eta controls sampling randomness: 0 = deterministic DDIM, 1 = fully stochastic.
    Defaults to DIFF['sample_eta']. More `steps` is what recovers the fine detail of
    real ECG; see the note in config.py."""
    steps = steps or C.DIFF["ddim_steps"]
    guidance = 1.0 if guidance is None else guidance
    eta = C.DIFF.get("sample_eta", 0.0) if eta is None else eta
    out = []
    for i in range(0, n, batch):
        b = min(batch, n - i)
        y = torch.full((b,), cls, dtype=torch.long, device=device)
        out.append(from_model_space(diffusion.ddim_sample(model, y, steps, guidance, eta=eta)))
    return np.concatenate(out)