"""Task and calibration-conditioned, three-expert auditory classification model."""

import torch
from torch import nn
from torch.nn import functional as F


class ResidualExpert(nn.Module):
    def __init__(self):
        super().__init__()
        self.norm = nn.LayerNorm(128)
        self.up = nn.Linear(128, 256)
        self.down = nn.Linear(256, 128)

    def forward(self, x):
        return x + self.down(F.gelu(self.up(self.norm(x))))


def centered(k, m):
    # Center both sides on support alone. Rows include support and query.
    x = k - k[:, :m].mean(1, keepdim=True)
    x = x - x.mean(2, keepdim=True)
    return x / x[:, :m].diagonal(dim1=1, dim2=2).mean(1).clamp_min(1e-10)[:, None, None]


def ridge(k, y):
    m = y.shape[1]
    bias = y.mean(1, keepdim=True)
    a = k[:, :m] + 0.1 * torch.eye(m, device=k.device)
    coeff, info = torch.linalg.solve_ex(a, y - bias)
    return k[:, m:] @ coeff + bias


def support_quality(k, y):
    """Four scale-free statistics per kernel, without query labels or identities."""
    m = y.size(1)
    g = k[:, :m]
    target = y @ y.mT
    count = target.sum(-1)
    diag = g.diagonal(dim1=1, dim2=2)
    intra = ((g * target).sum(2) - diag) / (count - 1).clamp_min(1)
    inter = (g * (1 - target)).sum(2) / (m - count).clamp_min(1)
    valid = (count > 1).float()
    return torch.stack(
        [
            ((intra - inter) * valid).mean(1),
            g.square().mean((1, 2)).sqrt(),
            diag.std(1, correction=0),
            valid.mean(1),
        ],
        1,
    )


class BranchMoE(nn.Module):
    def __init__(self):
        super().__init__()
        self.proj = nn.Linear(160, 128)
        self.position = nn.Parameter(torch.zeros(1, 5, 128))
        block = nn.TransformerEncoderLayer(
            128, 4, 512, 0.10, batch_first=True, activation="gelu", norm_first=True
        )
        self.temporal = nn.TransformerEncoder(block, 4, enable_nested_tensor=False)
        self.experts = nn.ModuleDict({v: ResidualExpert() for v in ("song", "attention", "shared")})
        self.gates = nn.ModuleDict({v: nn.Linear(128, 2) for v in ("song", "attention")})
        self.p = nn.Sequential(nn.LayerNorm(640), nn.Linear(640, 128), nn.GELU())
        self.s = nn.Sequential(nn.LayerNorm(950), nn.Linear(950, 128), nn.GELU(), nn.Linear(128, 128))
        self.t = nn.Sequential(nn.Linear(684, 64), nn.GELU(), nn.Linear(64, 32), nn.LayerNorm(32))
        self.match = nn.Linear(32, 3, bias=False)
        for name, dim in [
            ("feature_mean", 160),
            ("feature_std", 160),
            ("full_space_mean", 950),
            ("full_space_scale", 950),
            ("timing_scale", 684),
        ]:
            self.register_buffer(name, torch.ones(dim))
        self.task = nn.Embedding(3, 8)
        self.context = nn.Sequential(nn.Linear(9, 24), nn.GELU(), nn.Linear(24, 12))
        self.router = nn.Sequential(nn.Linear(20, 32), nn.GELU(), nn.Linear(32, 3))
        self.mix = nn.Parameter(torch.full((3, 2), -1.5))

    @torch.no_grad()
    def initialize(self, ck):
        # Load the learned spectral stack and the spatial MLP. Fixed CSP banks
        # and raw features come from the original paper feature extractor.
        for mod, pref in [
            (self.temporal, "encoder.temporal."),
            (self.proj, "encoder.tokenizer.proj."),
            (self.experts, "encoder.moe.experts."),
            (self.gates, "encoder.moe.gates."),
            (self.s, "full_space."),
        ]:
            for k, v in mod.state_dict().items():
                v.copy_(ck[pref + k])
        self.position.copy_(ck["encoder.position"])
        for k, v in self.named_buffers():
            v.copy_(ck[("encoder." if k.startswith("feature_") else "") + k])
        # The original full-space residual ends in a zero matrix; use a
        # non-degenerate initialization for the learned spatial kernel.
        nn.init.xavier_uniform_(self.s[-1].weight)

    def features(self, band, cov, task):
        kind = "song" if task == 0 else "attention"
        x = ((band - self.feature_mean) / self.feature_std).clamp(-8, 8)
        h = self.temporal(self.proj(x) + self.position)
        w = self.gates[kind](h.mean(1)).softmax(-1)
        h = w[:, 0, None, None] * self.experts["shared"](h) + w[:, 1, None, None] * self.experts[kind](h)
        return self.p(h.flatten(1)), self.s(
            ((cov - self.full_space_mean) / self.full_space_scale).clamp(-8, 8)
        )

    def tracks(self, x):
        return self.t((x / self.timing_scale).clamp(-8, 8))

    def forward(self, task, latent, t_support, t_query, kernels, y, personal=True, task_gate=True):
        """Batch of same-task episodes. t_query has [batch, condition, window, candidate, latent]."""
        b, m, c = y.shape
        k = [centered(v @ v[:, :m].mT, m) for v in latent]
        context = torch.cat([support_quality(u, y) for u in kernels] + [y.new_full((b, 1), m / 120)], 1)
        listener = self.context(context) if personal else y.new_zeros((b, 12))
        task_context = self.task.weight[task].expand(b, -1) if task_gate else y.new_zeros((b, 8))
        gate = self.router(torch.cat([task_context, listener], 1)).softmax(1)
        mix = self.mix[task].sigmoid()
        p, s = [ridge((1 - u) * a + u * d, y) for u, a, d in zip(mix, kernels, k)]
        # Contrast the target candidate with the within-window mean on support.
        st = t_support - t_support.mean(2, keepdim=True)
        proto = (st * y[:, :, :, None]).sum((1, 2)) / m
        direct = self.match(t_query)[..., task]
        temporal = direct + 0.25 * (t_query * proto[:, None, None, None, :]).mean(-1)
        t = temporal - temporal.mean(-1, keepdim=True)
        pred = (
            gate[:, 0, None, None, None] * p[:, None]
            + gate[:, 1, None, None, None] * s[:, None]
            + gate[:, 2, None, None, None] * t
        )
        return pred, p, s, t, gate


def objective(out, truth, selective=True):
    pred, p, s, t, _ = out
    ce = lambda z: F.cross_entropy(z.flatten(0, 1), truth.flatten())
    base = ce(8 * pred[:, 0]) + 0.10 * (ce(8 * p) + ce(8 * s)) + 0.05 * ce(t[:, 0])
    if not selective:
        return base
    # Candidates are presented in their fixed order. Compare correct-category
    # evidence at true alignment with a physical time shift for the same EEG.
    target = truth[..., None]
    gain = lambda z: (z[:, 0] - z[:, 1]).gather(-1, target).squeeze(-1)
    temporal = F.softplus(0.20 - gain(t)).mean()
    final = F.softplus(0.10 - 8 * gain(pred)).mean()
    return base + 0.10 * temporal + 0.12 * final
