"""Learn native spatial adapters while keeping the joint representation fixed."""
import numpy as np
import torch
from torch import nn

from complete_spatial_model import CompleteSpatialDecoder
from joint_four_train import DEVICE, MUSIC
from probe_native_spatial import prepare


NATIVE_WIDTHS={'nmedt':2640,'musin':2640,'dtu':10400}


class NativeGeometryDecoder(CompleteSpatialDecoder):
    def __init__(self,filters,native=True,separate_attention=True):
        super().__init__(filters,native=native,separate_attention=separate_attention)
        self.native_geometry=nn.ModuleDict()
        for name,width in NATIVE_WIDTHS.items():
            self.register_buffer(f'native_geometry_{name}_mean',torch.zeros(width))
            self.register_buffer(f'native_geometry_{name}_scale',torch.ones(width))
            adapter=nn.Sequential(nn.Linear(width,128),nn.LayerNorm(128),nn.GELU(),
                                  nn.Dropout(.2),nn.Linear(128,128))
            nn.init.zeros_(adapter[-1].weight)
            nn.init.zeros_(adapter[-1].bias)
            self.native_geometry[name]=adapter

    def forward(self,name,*inputs):
        if name not in self.native_geometry:
            return super().forward(name,*inputs)
        _,hidden=super().forward(name,*inputs[:-1])
        mean=getattr(self,f'native_geometry_{name}_mean')
        scale=getattr(self,f'native_geometry_{name}_scale')
        hidden=hidden+self.native_geometry[name](((inputs[-1]-mean)/scale).clamp(-8,8))
        return self.classifiers[self.task_for(name)](hidden),hidden


def prepare_native_geometry(data,feat,splits,model):
    for name,width in NATIVE_WIDTHS.items():
        if name not in data:
            continue
        raw=prepare(name,data[name])['native_csp' if name in MUSIC else 'native_full']
        assert raw.shape==(len(data[name]['label']),width)
        values=torch.as_tensor(np.array(raw),device=DEVICE)
        feat[name].append(values)
        source=values[splits[name][0]]
        getattr(model,f'native_geometry_{name}_mean').copy_(source.mean(0))
        getattr(model,f'native_geometry_{name}_scale').copy_(source.std(0).clamp_min(.01))
