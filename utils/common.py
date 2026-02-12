# coding : utf-8
# Author : yuxiang Zeng

import os
import random
import platform
import torch as t
import numpy as np
import sys

# Random Seed
def set_seed(seed):
    random.seed(seed)
    np.random.seed(seed)
    t.manual_seed(seed)
    t.cuda.manual_seed(seed)
    t.cuda.manual_seed_all(seed)
    os.environ['PYTHONHASHSEED'] = str(seed)
    t.backends.cudnn.deterministic = True
    t.backends.cudnn.benchmark = False


def makedir(path):
    path = path.strip()
    path = path.rstrip("\\")
    isExists = os.path.exists(path)
    if not isExists:
        os.makedirs(path)
        return True
    return False


def to_device(args, device):
    """
    Recursively move tensors to device.
    """
    if isinstance(args, list):
        return [to_device(arg, device) for arg in args]
    elif isinstance(args, tuple):
        return tuple(to_device(arg, device) for arg in args)
    elif isinstance(args, dict):
        return {key: to_device(value, device) for key, value in args.items()}
    elif hasattr(args, 'to'):
        return args.to(device)
    else:
        return args
