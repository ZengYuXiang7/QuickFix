# coding : utf-8
# Author : yuxiang Zeng



from torch.utils.data import Dataset, DataLoader
import numpy as np
import torch

def load_dataset(args):
    if args.dataset == 'abilene':
        data = np.load('./datasets/abilene.npy')[:args.times]
        thsh = np.percentile(data, args.quantile)
        data[data > thsh] = thsh
        data /= thsh
        return data.astype(np.float32)

    if args.dataset == 'geant':
        data = np.load('./datasets/geant.npy')[:args.times]
        thsh = np.percentile(data, args.quantile)
        data[data > thsh] = thsh
        data /= thsh
        return data.astype(np.float32)

    if args.dataset == 'harvard226':
        data = np.load('./datasets/harvard226.npy')[:args.times]
        thsh = np.percentile(data, args.quantile)
        data[data > thsh] = thsh
        data /= thsh
        return data.astype(np.float32)

    if args.dataset == 'wsdream':
        data = np.load('./datasets/wsdream.npy')[0]
        thsh = np.percentile(data, args.quantile)
        data[data > thsh] = thsh
        data /= thsh
        data = np.moveaxis(data, [0, 1, 2], [1, 2, 0])[:args.times]
        return data.astype(np.float32)


def random_split(data, train, valid=0.1):
    nonzeroIdx = data.nonzero()
    nonzeroIdx = np.vstack(nonzeroIdx).T
    tensorSize = np.prod(data.shape)

    train_size = int(tensorSize * train)
    valid_size = int(tensorSize * valid)

    p = np.random.permutation(len(nonzeroIdx))
    nonzeroIdx = nonzeroIdx[p]

    train_index = nonzeroIdx[:train_size]
    valid_index = nonzeroIdx[train_size:train_size + valid_size]
    test_index = nonzeroIdx[train_size + valid_size:]

    train_tensor = np.zeros(data.shape, dtype=np.float32)
    valid_tensor = np.zeros(data.shape, dtype=np.float32)
    test_tensor = np.zeros(data.shape, dtype=np.float32)

    train_tensor[tuple(train_index.T)] = data[tuple(train_index.T)]
    valid_tensor[tuple(valid_index.T)] = data[tuple(valid_index.T)]
    test_tensor[tuple(test_index.T)] = data[tuple(test_index.T)]

    return train_tensor, valid_tensor, test_tensor


class TensorDataset(Dataset):

    def __init__(self, data):
        self.data = torch.from_numpy(data)
        self.nonzeroIdx = torch.from_numpy(np.vstack(data.nonzero()).T)

    def __len__(self):
        return self.nonzeroIdx.shape[0]

    def __getitem__(self, idx):
        timeIdx, userIdx, servIdx = self.nonzeroIdx[idx]
        return timeIdx, userIdx, servIdx, self.data[timeIdx, userIdx, servIdx]


# Path: tensor/datasets/sequential.py
class SequentialTensorDataModule:

    def __init__(self, args):
        self.args = args
        self.window = args.window
        self.reset()
        self.raw_tensor = load_dataset(args)
        self.train_tensor, self.valid_tensor, self.test_tensor = random_split(self.raw_tensor, args.density)

    def reset(self):
        self.startIdx = -self.window

    def move_next(self):
        self.startIdx += self.window
        return self.startIdx < self.raw_tensor.shape[0]

    def get_loaders(self):
        startIdx, endIdx = self.startIdx, self.startIdx + self.window

        trainset = TensorDataset(self.train_tensor[startIdx:endIdx])
        trainLoader = DataLoader(trainset, shuffle=True, batch_size=self.args.batchsize, pin_memory=True, drop_last=True)

        validset = TensorDataset(self.valid_tensor[startIdx:endIdx])
        validLoader = DataLoader(validset, shuffle=False, batch_size=self.args.batchsize, pin_memory=True, drop_last=True)

        testset = TensorDataset(self.test_tensor[startIdx:endIdx])
        testLoader = DataLoader(testset, shuffle=False, batch_size=self.args.batchsize, pin_memory=True, drop_last=False)

        return trainLoader, validLoader, testLoader
