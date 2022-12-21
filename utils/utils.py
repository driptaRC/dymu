#
# Authors: Simon Vandenhende
# Licensed under the CC BY-NC 4.0 license (https://creativecommons.org/licenses/by-nc/4.0/)

import os
import torch
import torch.nn.functional as F
import cv2
import random
import numpy as np
from data import custom_transformations as tr
from torchvision import transforms

def mkdir_if_missing(directory):
    if not os.path.exists(directory):
        try:
            os.makedirs(directory)
        except OSError as e:
            if e.errno != errno.EEXIST:
                raise

def set_seed(seed):
    np.random.seed(seed)
    random.seed(seed)

    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed(seed)
        torch.cuda.manual_seed_all(seed)

    torch.backends.cudnn.enabled = True
    torch.backends.cudnn.benchmark = False
    torch.backends.cudnn.deterministic = True

def get_device(no_cuda=False):
    return torch.device('cuda:0' if torch.cuda.is_available() and not no_cuda else 'cpu')

class AverageMeter(object):
    def __init__(self, name, fmt=':f'):
        self.name = name
        self.fmt = fmt
        self.reset()

    def reset(self):
        self.val = 0
        self.avg = 0
        self.sum = 0
        self.count = 0

    def update(self, val, n=1):
        self.val = val
        self.sum += val * n
        self.count += n
        self.avg = self.sum / self.count

    def __str__(self):
        fmtstr = '{name} {val' + self.fmt + '} ({avg' + self.fmt + '})'
        return fmtstr.format(**self.__dict__)


class ProgressMeter(object):
    def __init__(self, num_batches, meters, prefix=""):
        self.batch_fmtstr = self._get_batch_fmtstr(num_batches)
        self.meters = meters
        self.prefix = prefix

    def display(self, batch):
        entries = [self.prefix + self.batch_fmtstr.format(batch)]
        entries += [str(meter) for meter in self.meters]
        print('\t'.join(entries))

    def _get_batch_fmtstr(self, num_batches):
        num_digits = len(str(num_batches // 1))
        fmt = '{:' + str(num_digits) + 'd}'
        return '[' + fmt + '/' + fmt.format(num_batches) + ']'


# def get_output(output, task):
#     output = output.permute(0, 2, 3, 1)
    
#     if task == 'normals':
#         output = (F.normalize(output, p = 2, dim = 3) + 1.0) * 255 / 2.0
    
#     elif task in {'semseg', 'human_parts'}:
#         _, output = torch.max(output, dim=3)
    
#     elif task in {'edge', 'sal'}:
#         output = torch.squeeze(255 * 1 / (1 + torch.exp(-output)))
    
#     elif task in {'depth'}:
#         pass
    
#     else:
#         raise ValueError('Select one of the valid tasks')

#     return output

def normal_ize(bottom, dim=1):
    qn = torch.norm(bottom, p=2, dim=dim).unsqueeze(dim=dim) + 1e-12

    return bottom.div(qn)

def get_output(output, task):
    output = output.permute(0, 2, 3, 1)
    if task == 'normals':
        output = (normal_ize(output, dim=3) + 1.0) * 255 / 2.0
    elif task in {'semseg', 'human_parts'}:
        _, output = torch.max(output, dim=3)
    elif task in {'edge', 'sal'}:
        output = torch.squeeze(255 * 1 / (1 + torch.exp(-output)))
    elif task in {'depth'}:
        pass
    else:
        raise ValueError('Select one of the valid tasks')

    return output.cpu().data.numpy()

def get_val_transforms():
    FLAGVALS = {'image': cv2.INTER_CUBIC, 
            'depth': cv2.INTER_LINEAR, 
            'semseg': cv2.INTER_NEAREST, 
            'normals': cv2.INTER_CUBIC
    }
    val_transforms = []
    val_transforms.extend([tr.FixedResize(resolutions={x: tuple((512, 512)) for x in FLAGVALS},
                                         flagvals={x: FLAGVALS[x] for x in FLAGVALS})])
    val_transforms.extend([tr.AddIgnoreRegions(), tr.ToTensor()])
    val_transforms = transforms.Compose(val_transforms)
    return val_transforms 

def get_train_transforms():
    FLAGVALS = {'image': cv2.INTER_CUBIC, 
            'depth': cv2.INTER_LINEAR, 
            'semseg': cv2.INTER_NEAREST, 
            'normals': cv2.INTER_CUBIC
    }
    tr_transforms = [tr.RandomHorizontalFlip()]
    tr_transforms.extend([tr.ScaleNRotate(rots=(-20, 20), scales=(.75, 1.25),
                                              flagvals={x: FLAGVALS[x] for x in FLAGVALS})])
    tr_transforms.extend([tr.FixedResize(resolutions={x: tuple((512, 512)) for x in FLAGVALS},
                                         flagvals={x: FLAGVALS[x] for x in FLAGVALS})])
    tr_transforms.extend([tr.AddIgnoreRegions(), tr.ToTensor()])
    tr_transforms = transforms.Compose(tr_transforms)

    return tr_transforms 