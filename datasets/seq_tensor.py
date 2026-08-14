import numpy as np
import torch
from torch.utils.data import DataLoader, Dataset


def load_dataset(config):
    if config.dataset == 'abilene':
        data = np.load('./datasets/abilene.npy')[:config.num_slots]
        thsh = np.percentile(data, config.quantile)
        data[data > thsh] = thsh
        data /= thsh
        return data.astype(np.float32)

    if config.dataset == 'geant':
        data = np.load('./datasets/geant.npy')[:config.num_slots]
        thsh = np.percentile(data, config.quantile)
        data[data > thsh] = thsh
        data /= thsh
        return data.astype(np.float32)

    if config.dataset == 'harvard226':
        data = np.load('./datasets/harvard226.npy')[:config.num_slots]
        thsh = np.percentile(data, config.quantile)
        data[data > thsh] = thsh
        data /= thsh
        return data.astype(np.float32)

    if config.dataset == 'wsdream':
        data = np.load('./datasets/wsdream.npy')[0].transpose(2, 0, 1)[:config.num_slots]
        thsh = np.percentile(data, config.quantile)
        data[data > thsh] = thsh
        data /= thsh
        return data.astype(np.float32)


def random_split(data, train, valid=0.1):
    nonzeroIdx = data.nonzero()
    nonzeroIdx = np.vstack(nonzeroIdx).T
    tensorSize = np.prod(data.shape)

    train_size = int(tensorSize * train)
    valid_size = min(int(tensorSize * valid), max(0, len(nonzeroIdx) - train_size) // 2)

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

    def __init__(self, config):
        self.config = config
        self.window = config.num_times
        self.reset()

        self.raw_tensor = load_dataset(config)
        self.train_tensor, self.valid_tensor, self.test_tensor = random_split(self.raw_tensor, config.density)

    def reset(self):
        self.startIdx = -self.config.num_offsets

    def move_next(self):
        self.startIdx += self.config.num_offsets
        return self.startIdx + self.window + self.config.num_preds < self.config.num_slots

    def get_loaders(self):
        startIdx, endIdx = self.startIdx, self.startIdx + self.window

        trainset = TensorDataset(self.train_tensor[startIdx:endIdx])
        trainLoader = DataLoader(trainset, shuffle=True, batch_size=self.config.batchsize, pin_memory=True, drop_last=True)

        validset = TensorDataset(self.valid_tensor[startIdx:endIdx])
        validLoader = DataLoader(validset, shuffle=False, batch_size=self.config.batchsize * 16, pin_memory=True, drop_last=True)

        testset = TensorDataset(self.test_tensor[startIdx:endIdx])
        testLoader = DataLoader(testset, shuffle=False, batch_size=self.config.batchsize * 16, pin_memory=True, drop_last=False)

        return trainLoader, validLoader, testLoader

    def get_online_loaders(self):
        # 表示为nums of windows后的 nums of preds个时间步
        # h
        startIdx, endIdx = self.startIdx + self.window, self.startIdx + self.window + self.config.num_preds

        trainset = TensorDataset(self.train_tensor[startIdx:endIdx])
        trainLoader = DataLoader(trainset, shuffle=True, batch_size=self.config.batchsize, pin_memory=True, drop_last=True)

        validset = TensorDataset(self.valid_tensor[startIdx:endIdx])
        validLoader = DataLoader(validset, shuffle=False, batch_size=self.config.batchsize * 16, pin_memory=True, drop_last=True)

        testset = TensorDataset(self.test_tensor[startIdx:endIdx])
        testLoader = DataLoader(testset, shuffle=False, batch_size=self.config.batchsize, pin_memory=True, drop_last=False)

        return trainLoader, validLoader, testLoader

    def get_per_slice_loaders(self):
        # 表示为nums of windows后的 nums of preds个时间步
        startIdx, endIdx = self.startIdx + self.window, self.startIdx + self.window + self.config.num_preds

        all_per_slice_train_loader = []
        all_per_slice_valid_loader = []
        all_per_slice_test_loader = []

        all_len = endIdx - startIdx
        for idx in range(all_len):
            # print(startIdx, startIdx+idx + 1)
            trainset = TensorDataset(self.train_tensor[startIdx:startIdx + idx + 1])
            trainLoader = DataLoader(trainset, shuffle=True, batch_size=self.config.batchsize, pin_memory=True, drop_last=True)

            validset = TensorDataset(np.expand_dims(self.valid_tensor[startIdx+idx], axis=0))
            validLoader = DataLoader(validset, shuffle=False, batch_size=self.config.batchsize * 16, pin_memory=True, drop_last=True)

            testset = TensorDataset(np.expand_dims(self.test_tensor[startIdx+idx], axis=0))
            testLoader = DataLoader(testset, shuffle=False, batch_size=self.config.batchsize, pin_memory=True, drop_last=False)

            all_per_slice_train_loader.append(trainLoader)
            all_per_slice_valid_loader.append(validLoader)
            all_per_slice_test_loader.append(testLoader)

        return all_per_slice_train_loader, all_per_slice_valid_loader, all_per_slice_test_loader

    def get_predictor_loaders(self):

        # [Ts + W + S - F,  Ts + W + S]
        endIdx = self.startIdx + self.window + self.config.num_offsets
        startIdx = endIdx - self.config.num_preds


        trainLoader = DataLoader(TensorDataset(self.train_tensor[startIdx:endIdx]), shuffle=True,
                                 batch_size=self.config.batchsize, pin_memory=True, drop_last=True)
        validLoader = DataLoader(TensorDataset(self.valid_tensor[startIdx:endIdx]), shuffle=False,
                                 batch_size=self.config.batchsize * 16, pin_memory=True, drop_last=True)
        testLoader = DataLoader(TensorDataset(self.test_tensor[startIdx:endIdx]), shuffle=False,
                                batch_size=self.config.batchsize * 16, pin_memory=True, drop_last=False)
        return trainLoader, validLoader, testLoader
