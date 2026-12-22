"""PredANN++ native 128-channel, 3-second encoder and common robust scaling."""

import torch
from torch import nn
from task_models import module, source


def atomic_save(state, path):
    temporary = path.with_suffix(".partial.pt")
    torch.save(state, temporary)
    temporary.replace(path)


def robust(x):
    lo, m, hi = torch.quantile(
        x, torch.tensor([0.25, 0.5, 0.75], device=x.device), dim=-1, keepdim=True
    )
    return ((x - m) / (hi - lo).masked_fill(hi == lo, 1)).clamp(-20, 20)


def model():
    from collections import OrderedDict

    cls = module(source("modeling_fineEMenc.py"), "papp128_fair").Comp1FineEMEncoder
    return nn.Sequential(
        OrderedDict(
            emenc=cls(),
            norm=nn.LayerNorm(512, eps=1e-6),
            projector1=nn.Sequential(
                nn.Linear(512, 256, bias=False),
                nn.BatchNorm1d(256),
                nn.ReLU(),
                nn.Linear(256, 10, bias=False),
            ),
        )
    )
