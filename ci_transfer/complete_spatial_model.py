"""Retain the full covariance within the spatial branch, alongside lateral features."""
import numpy as np
import torch
from torch import nn

from joint_four_train import DEVICE, MUSIC
from joint_known_listeners import KnownListenerDecoder
from probe_full_spatial import prepare


class CompleteSpatialDecoder(KnownListenerDecoder):
    def __init__(self,filters,native=True,separate_attention=False):
        super().__init__(filters,native=native,separate_attention=separate_attention)
        self.complete_spatial=True
        self.register_buffer('full_space_mean',torch.zeros(950))
        self.register_buffer('full_space_scale',torch.ones(950))
        self.full_space=nn.Sequential(nn.LayerNorm(950),nn.Linear(950,128),nn.GELU(),nn.Linear(128,128))
        nn.init.zeros_(self.full_space[-1].weight)
        nn.init.zeros_(self.full_space[-1].bias)

    def forward(self,name,*inputs):
        _,hidden=super().forward(name,*inputs[:-1])
        full=((inputs[-1]-self.full_space_mean)/self.full_space_scale).clamp(-8,8)
        residual=self.full_space(full)
        if name not in MUSIC:
            residual=residual*inputs[4][:,None]
        hidden=hidden+residual
        return self.classifiers[self.task_for(name)](hidden),hidden


def prepare_full_features(data,feat,splits,model):
    for name,d in data.items():
        full=prepare(name,d)
        assert full.shape==(len(d['label']),950) and np.isfinite(full).all()
        feat[name].append(torch.as_tensor(full,device=DEVICE))
    with torch.no_grad():
        training=torch.cat([feat[n][-1][splits[n][0]] for n in data])
        model.full_space_mean.copy_(training.mean(0))
        model.full_space_scale.copy_(training.std(0).clamp_min(.01))
