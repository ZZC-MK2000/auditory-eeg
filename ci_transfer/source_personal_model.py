"""Training-only individual heads; frozen inference still uses one shared encoder."""
import torch
from torch import nn

from complete_spatial_model import CompleteSpatialDecoder
from joint_four_train import MUSIC


class SourcePersonalDecoder(CompleteSpatialDecoder):
    def __init__(self,filters,listener_counts,native=True,separate_attention=False):
        super().__init__(filters,native=native,separate_attention=separate_attention)
        self.listener_counts=listener_counts
        self.listener_classifiers=nn.ModuleDict({n:nn.Linear(128,count*self.classifiers[self.task_for(n)].out_features)
                                               for n,count in listener_counts.items()})

    def initialize_listener_heads(self):
        with torch.no_grad():
            for name,head in self.listener_classifiers.items():
                source=self.classifiers[self.task_for(name)]
                count=self.listener_counts[name]
                head.weight.copy_(source.weight.repeat(count,1))
                head.bias.copy_(source.bias.repeat(count))

    def listener_logits(self,name,hidden,people):
        classes=self.classifiers[self.task_for(name)].out_features
        scores=self.listener_classifiers[name](hidden).reshape(len(hidden),self.listener_counts[name],classes)
        return scores[torch.arange(len(hidden),device=hidden.device),people]
