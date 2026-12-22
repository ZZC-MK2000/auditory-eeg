"""Three independent personal experts. No auxiliary input to the decision rule."""

import torch
from torch import nn
from torch.nn import functional as F
from conditional_branch_moe import BranchMoE, centered, support_quality, ridge

P_KEYS = ("prior", "spectrum", "tokens")
S_KEYS = ("common", "mirror", "learned", "native_full", "native_csp")


def gram(x, m, standard=False):
    """All feature-wise scaling and trace normalization use support only."""
    if standard:
        ref = x[:, :m]
        var, mean = torch.var_mean(ref, dim=1, correction=0, keepdim=True)
        x = (x - mean) * (var + 0.1 * var.mean(-1, keepdim=True) + 1e-8).rsqrt()
    return centered(x @ x[:, :m].mT, m)


class UnifiedSpatialMoE(BranchMoE):
    def __init__(self):
        super().__init__()
        # The original features() now returns routed tokens before compression.
        self.p = nn.Identity()
        del self.mix, self.context
        self.router = nn.ModuleList(
            [nn.Sequential(nn.Linear(13, 32), nn.GELU(), nn.Linear(32, 1)) for _ in range(3)]
        )
        self.p_logits = nn.Parameter(torch.tensor([[0.0, 0.0, -1.5]] * 3))
        self.s_logits = nn.Parameter(
            torch.tensor(
                [[-1.0, -2.0, -2.0, 0.0, 1.0], [-0.5, -2.0, -2.0, 1.0, 0.0], [0.0, -1.0, -2.0, 0.0, 0.0]]
            )
        )
        # Per-component support quality and calibration size can adjust kernel weights.
        self.adjust = nn.Sequential(nn.Linear(5, 16), nn.GELU(), nn.Linear(16, 1))
        nn.init.zeros_(self.adjust[-1].weight)
        nn.init.zeros_(self.adjust[-1].bias)

    @staticmethod
    def context_features(k, y):
        b, m, _ = y.shape
        return torch.cat([support_quality(k, y), y.new_full((b, 1), m / 120)], 1)

    def blend(self, blocks, keys, logits, y, personal=True, omit=()):
        active = [k for k in keys if k in blocks and k not in omit]
        if not active:
            raise ValueError("No active feature in branch")
        weights = y.new_full((len(y), len(keys)), float("-inf"))
        for n in active:
            pos = keys.index(n)
            adjustment = self.adjust(self.context_features(blocks[n], y)).squeeze(1) if personal else 0.0
            weights[:, pos] = logits[pos] + adjustment
        weights = weights.softmax(1)
        k = sum(weights[:, keys.index(n), None, None] * blocks[n] for n in active)
        return k, weights

    def read_branch(self, task, j, k, y, personal):
        features = self.context_features(k, y) if personal else y.new_zeros(len(y), 5)
        score = self.router[j](torch.cat([self.task.weight[task].expand(len(y), -1), features], 1))
        return ridge(k, y), score

    def temporal_expert(self, task, ts, tq, y, personal):
        m = y.size(1)
        st = ts - ts.mean(2, keepdim=True)
        proto = (st * y[..., None]).sum((1, 2)) / m
        t = self.match(tq)[..., task] + 0.25 * (tq * proto[:, None, None, None, :]).mean(-1)
        t = t - t.mean(-1, keepdim=True)
        # Reliability uses calibration candidate scores only, before adding the prototype.
        if personal:
            h = self.match(st)[..., task]
            context = self.context_features(gram(h, m), y)
        else:
            context = y.new_zeros(len(y), 5)
        score = self.router[2](torch.cat([self.task.weight[task].expand(len(y), -1), context], 1))
        return t / 8, score

    @staticmethod
    def combine(experts, keep=(0, 1, 2)):
        """Masked softmax. Dropped experts cannot affect the gate or prediction."""
        if not keep:
            raise ValueError("At least one expert is required")
        g = torch.cat(
            [
                logit if j in keep else torch.full_like(logit, float("-inf"))
                for j, (_, logit) in enumerate(experts)
            ],
            1,
        ).softmax(1)
        z = sum(g[:, j, None, None, None] * experts[j][0] for j in keep)
        return z, g

    def forward(self, task, P, S, ts, tq, y, personal=True, omit=()):
        pk, pw = self.blend(P, P_KEYS, self.p_logits[task], y, personal, omit)
        sk, sw = self.blend(S, S_KEYS, self.s_logits[task], y, personal, omit)
        p, pg = self.read_branch(task, 0, pk, y, personal)
        s, sg = self.read_branch(task, 1, sk, y, personal)
        t, tg = self.temporal_expert(task, ts, tq, y, personal)
        experts = ((p[:, None], pg), (s[:, None], sg), (t, tg))
        z, g = self.combine(experts)
        return z, experts, g, pw, sw


def training_loss(out, truth, selective=True):
    z, experts = out[:2]
    p, s, t = [8 * x for x, _ in experts]

    def ce(x):
        return F.cross_entropy(x[:, 0].flatten(0, 1), truth.flatten())

    loss = ce(8 * z) + 0.1 * (ce(p) + ce(s)) + 0.05 * ce(t)
    if selective:

        def gain(x):
            return (x[:, 0] - x[:, 1]).gather(-1, truth[..., None]).squeeze(-1)

        loss = (
            loss
            + 0.10 * F.softplus(0.20 - gain(t)).mean()
            + 0.12 * F.softplus(0.10 - gain(8 * z)).mean()
        )
    return loss
