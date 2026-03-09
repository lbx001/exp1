"""
Custom DataLoader and collate functions for RT-DETR.
"""

import torch
import torch.utils.data as data

from src.core import register

__all__ = ['DataLoader']


def collate_fn(batch):
    images, targets = zip(*batch)
    return list(images), list(targets)


@register
class DataLoader(data.DataLoader):
    __inject__ = ['dataset', 'collate_fn']

    def __repr__(self):
        format_string = self.__class__.__name__ + '('
        format_string += '\n    batch_size={}'.format(self.batch_size)
        format_string += '\n    num_workers={}'.format(self.num_workers)
        format_string += '\n    drop_last={}'.format(self.drop_last)
        format_string += '\n)'
        return format_string
