"""An EEG-only waveform path inside the temporal branch of the shared model."""
import torch
from torch import nn
from torch.nn import functional as F

from complete_spatial_model import CompleteSpatialDecoder
from joint_four_train import DEVICE


class WaveformTemporalDecoder(CompleteSpatialDecoder):
    def __init__(self,filters,native=True,separate_attention=True):
        super().__init__(filters,native=native,separate_attention=separate_attention)
        self.waveform_temporal=True
        self.wave_encoder=nn.Sequential(
            nn.Conv1d(19,64,25,stride=2,padding=12,bias=False),nn.GroupNorm(8,64),nn.GELU(),
            nn.Conv1d(64,64,25,stride=2,padding=12,groups=64,bias=False),nn.GELU(),
            nn.Conv1d(64,64,1),nn.GELU(),nn.AdaptiveAvgPool1d(5),nn.Flatten(),
            nn.LayerNorm(320),nn.Linear(320,128),nn.GELU())
        self.wave_residual=nn.Linear(128,128)
        self.wave_caption=nn.Linear(128,512)
        for layer in (self.wave_residual,self.wave_caption):
            nn.init.zeros_(layer.weight)
            nn.init.zeros_(layer.bias)

    def encode_wave(self,wave):
        wave=wave-wave.mean(-1,keepdim=True)
        scale=wave.square().mean((1,2),keepdim=True).clamp_min(1e-8).sqrt()
        return self.wave_encoder((wave/scale).clamp(-12,12))

    def forward(self,name,*inputs):
        _,hidden=super().forward(name,*inputs[:-1])
        hidden=hidden+self.wave_residual(self.encode_wave(inputs[-1]))
        return self.classifiers[self.task_for(name)](hidden),hidden

    def describe_wave(self,band,wave):
        return F.normalize(super().describe(band)+self.wave_caption(self.encode_wave(wave)),dim=-1)


def prepare_wave_features(data,feat):
    for name,d in data.items():
        assert d['raw'].shape[1:]==(19,500)
        feat[name].append(torch.as_tensor(d['raw'],device=DEVICE))
