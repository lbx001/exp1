"""
Data transforms for RT-DETR training pipeline.
"""

import torch
import torchvision
torchvision.disable_beta_transforms_warning()

import torchvision.transforms.v2 as T

from src.core import register

__all__ = ['Compose', 'RandomHorizontalFlip', 'RandomResize', 'Resize', 'ToImageTensor',
           'ConvertDtype', 'SanitizeBoundingBox', 'Normalize', 'PadToSize']


@register
class Compose(T.Compose):
    def __repr__(self):
        format_string = self.__class__.__name__ + '('
        for t in self.transforms:
            format_string += '\n'
            format_string += f'    {t}'
        format_string += '\n)'
        return format_string


@register
class RandomHorizontalFlip(T.RandomHorizontalFlip):
    pass


@register
class RandomResize(object):
    def __init__(self, sizes, max_size=None):
        assert isinstance(sizes, (list, tuple))
        self.sizes = sizes
        self.max_size = max_size

    def __call__(self, img, target=None):
        size = self.sizes[torch.randint(len(self.sizes), (1,)).item()]
        return T.Resize(size, max_size=self.max_size)(img, target)


@register
class Resize(T.Resize):
    pass


@register
class ToImageTensor(T.ToImageTensor):
    pass


@register
class ConvertDtype(T.ConvertDtype):
    pass


@register
class SanitizeBoundingBox(T.SanitizeBoundingBox):
    pass


@register
class Normalize(T.Normalize):
    pass


@register
class PadToSize(object):
    def __init__(self, spatial_size):
        self.spatial_size = spatial_size

    def __call__(self, img, target=None):
        h, w = img.shape[-2:]
        ph = self.spatial_size[0] - h
        pw = self.spatial_size[1] - w
        img = torch.nn.functional.pad(img, (0, pw, 0, ph))
        return img, target
