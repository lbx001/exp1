"""by lyuwenyu
"""

import torch 
import torch.nn as nn 
import torch.nn.functional as F 

import random 
import numpy as np 

from src.core import register


__all__ = ['RTDETR', ]


@register
class RTDETR(nn.Module):
    __inject__ = ['backbone', 'encoder', 'decoder']

    def __init__(self, backbone: nn.Module, encoder, decoder, multi_scale=None, soep=None):
        super().__init__()
        self.backbone = backbone
        self.decoder = decoder
        self.encoder = encoder
        self.multi_scale = multi_scale
        self.soep = soep  # 可选的SOEP模块，用于增强小目标检测
        
    def forward(self, x, targets=None):
        if self.multi_scale and self.training:
            sz = np.random.choice(self.multi_scale)
            x = F.interpolate(x, size=[sz, sz])

        feats = self.backbone(x)

        if self.soep is not None:
            # SOEP需要backbone返回[P2, P3, P4, P5]（return_idx=[0,1,2,3]）
            p2 = feats[0]  # stride 4特征图
            p3 = feats[1]  # stride 8特征图
            p3_enhanced = self.soep(p2, p3)
            feats = [p3_enhanced] + list(feats[2:])  # [增强P3, P4, P5]

        x = self.encoder(feats)        
        x = self.decoder(x, targets)

        return x
    
    def deploy(self, ):
        self.eval()
        for m in self.modules():
            if hasattr(m, 'convert_to_deploy'):
                m.convert_to_deploy()
        return self 
