"""
reference: 
https://github.com/ultralytics/yolov5/blob/master/utils/torch_utils.py#L404

by lyuwenyu
"""

import torch
import torch.nn as nn 

import math
from copy import deepcopy

from src.core import register
import src.misc.dist as dist 


__all__ = ['ModelEMA']


@register
class ModelEMA(object):
    """Model Exponential Moving Average"""
    def __init__(self, model: nn.Module, decay: float=0.9999, warmups: int=2000):
        super().__init__()
        self.module = deepcopy(dist.de_parallel(model)).eval()
        self.decay = decay 
        self.warmups = warmups
        self.updates = 0
        self.decay_fn = lambda x: decay * (1 - math.exp(-x / warmups))
        
        for p in self.module.parameters():
            p.requires_grad_(False)

    def update(self, model: nn.Module):
        with torch.no_grad():
            self.updates += 1
            d = self.decay_fn(self.updates)

            msd = dist.de_parallel(model).state_dict()
            for k, v in self.module.state_dict().items():
                if v.dtype.is_floating_point:
                    v *= d
                    v += (1 - d) * msd[k].detach()
            
    def to(self, *args, **kwargs):
        self.module = self.module.to(*args, **kwargs)
        return self

    def state_dict(self, ):
        return dict(module=self.module.state_dict(), updates=self.updates, warmups=self.warmups)
    
    def load_state_dict(self, state):
        self.module.load_state_dict(state['module']) 
        if 'updates' in state:
            self.updates = state['updates']

    def extra_repr(self) -> str:
        return f'decay={self.decay}, warmups={self.warmups}'
