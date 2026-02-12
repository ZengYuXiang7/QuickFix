import torch
import numpy as np


def ErrMetrics(true, pred):
    if len(true) == 0:
        return 0, 0
    true = true.cpu().numpy()
    pred = pred.cpu().numpy()
    nonzeroIdx = true.nonzero()
    true = true[nonzeroIdx]
    pred = pred[nonzeroIdx]
    NRMSE = np.sqrt(np.sum((true - pred) ** 2)) / np.sqrt(np.sum(true ** 2))
    NMAE = np.sum(np.abs(true - pred)) / np.sum(true)
    return NRMSE, NMAE


class VectorMetricComputer:
    def __init__(self, size, device):
        self.writeIdx = 0
        self.preds = torch.zeros((size,)).to(device)
        self.reals = torch.zeros((size,)).to(device)

    def append(self, preds, reals):
        # solve TypeError: len() of a 0-d tensor
        self.preds[self.writeIdx:self.writeIdx + preds.numel()] = preds.cpu()
        self.reals[self.writeIdx:self.writeIdx + preds.numel()] = reals.cpu()
        self.writeIdx += preds.numel()

    def reset(self):
        self.writeIdx = 0

    def compute(self):
        NRMSE, NMAE = ErrMetrics(self.reals[:self.writeIdx], self.preds[:self.writeIdx])
        return {
            'NRMSE': NRMSE,
            'NMAE': NMAE
        }


class TensorMetricComputer:

    def __init__(self, shape, device):
        self.writeIdx = 0
        self.preds = torch.zeros(shape)
        self.reals = torch.zeros(shape)

    def append(self, preds, reals, tIdx, uIdx, sIdx):
        tIdx, uIdx, sIdx = tIdx.cpu(), uIdx.cpu(), sIdx.cpu()
        self.preds[self.writeIdx + tIdx, uIdx, sIdx] = preds.cpu()
        self.reals[self.writeIdx + tIdx, uIdx, sIdx] = reals.cpu()

    def reset(self):
        self.writeIdx = 0
        self.preds.zero_()
        self.reals.zero_()

    def compute(self):
        flat_reals = self.reals[:self.writeIdx].flatten()
        flat_preds = self.preds[:self.writeIdx].flatten()
        NRMSE, NMAE = ErrMetrics(flat_reals, flat_preds)
        return {
            'NRMSE': NRMSE,
            'NMAE': NMAE
        }

    def shift(self, offset):
        self.writeIdx += offset