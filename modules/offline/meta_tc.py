import numpy as np
import torch
from torch.nn import *
from abc import ABC, abstractmethod
from torch.utils.data import DataLoader


class ErrorMetrics:

    def __init__(self, size, device):
        self.true = torch.zeros((size,)).to(device)
        self.pred = torch.zeros((size,)).to(device)
        self.size = size
        self.device = device
        self.writeIdx = 0

    def append(self, true, pred):
        assert len(true) == len(pred)
        self.true[self.writeIdx:self.writeIdx + len(true)] = true
        self.pred[self.writeIdx:self.writeIdx + len(pred)] = pred
        self.writeIdx += len(true)

    def compute(self):
        true = self.true[:self.writeIdx].cpu().numpy()
        pred = self.pred[:self.writeIdx].cpu().numpy()
        return ErrMetrics(true, pred)

    def reset(self):
        self.true = torch.zeros(self.size).to(self.device)
        self.pred = torch.zeros(self.size).to(self.device)
        self.writeIdx = 0


def ErrMetrics(true, pred):
    nonzeroIdx = true.nonzero()
    true = true[nonzeroIdx]
    pred = pred[nonzeroIdx]
    NRMSE = np.sqrt(np.sum((true - pred) ** 2)) / np.sqrt(np.sum(true ** 2))
    NMAE = np.sum(np.abs(true - pred)) / np.sum(true)
    return float(NRMSE), float(NMAE)


def TopKRegret(beam_m, beam_2m):
    # beam_m: [beam]
    # beam_2m: [beam]
    beam_m_score = torch.sum(beam_m, dim=-1)
    beam_2m_score = torch.sum(beam_2m, dim=-1)
    regret = torch.abs(beam_2m_score - beam_m_score) / beam_m.shape[0]

    return regret.mean().item()


def to_device(args, device):
    return [arg.to(device) for arg in args]


class MetaTC(Module, ABC):

    def __init__(self, args):

        super().__init__()

        # Basic Params
        self.args = args
        self.device = args.device
        self.window = args.window
        self.num_users = args.num_users
        self.num_items = args.num_items
        self.num_times = args.num_times
        self.rank = args.rank
        self.channels = args.channels

        # Shared Components
        self.user_embeds = Embedding(args.num_users, self.rank)
        self.item_embeds = Embedding(args.num_items, self.rank)
        self.time_embeds = Embedding(args.num_times, self.rank)

        # Optimization
        self.loss = MSELoss()

        # Misc
        self.errorMetrics = None

        # AMP
        self.amp = args.amp
        self.scaler = torch.amp.GradScaler('cuda', enabled=self.amp)

        # Adv
        self.eps = self.args.eps


    @abstractmethod
    def forward(self, uIdx, iIdx, tIdx, return_embeds=False):
        pass

    @abstractmethod
    def get_embeddings(self, idx, select):
        pass

    @abstractmethod
    def get_score(self, user_embeds, item_embeds, time_embeds):
        pass

    def train_one_epoch(self, trainLoader:DataLoader):
        self.train()
        losses = []
        for batch in tqdm(trainLoader):
            self.optimizer.zero_grad()
            uIdx, iIdx, tIdx, reals = to_device(batch, self.device)

            with torch.amp.autocast('cuda', enabled=self.amp):
                preds = self.forward(uIdx, iIdx, tIdx)
                preds = preds.reshape(reals.shape)
                loss = self.loss(preds, reals)
            self.scaler.scale(loss).backward()
            self.scaler.step(self.optimizer)
            self.scaler.update()
            losses.append(loss.item())
            self.scheduler.step()
        return sum(losses) / len(losses)

    @torch.no_grad()
    def valid_one_epoch(self, validLoader):
        self.eval()
        metrics = self._get_metrics_computer(len(validLoader.dataset))

        metrics.reset()
        for batch in validLoader:
            uIdx, iIdx, tIdx, reals = to_device(batch, self.device)
            with torch.amp.autocast('cuda', enabled=self.amp):
                preds = self.forward(uIdx, iIdx, tIdx)
            preds = preds.reshape(reals.shape)
            metrics.append(reals, preds)
        return metrics.compute()

    @torch.no_grad()
    def test_one_epoch(self, testLoader):
        self.eval()
        metrics = ErrorMetrics(len(testLoader.dataset), self.device)
        metrics.reset()
        for batch in tqdm(testLoader):
            uIdx, iIdx, tIdx, reals = to_device(batch, self.device)
            preds = self.forward(uIdx, iIdx, tIdx)
            preds = preds.reshape(reals.shape)
            metrics.append(reals, preds)
        return metrics.compute()

    @torch.no_grad()
    def infer_full_tensor(self, fullLoader):
        self.eval()

        predTensor = torch.zeros(*fullLoader.dataset.tensor.shape, device=self.device)
        for batch in fullLoader:
            uIdx, iIdx, tIdx, reals = to_device(batch, self.device)
            preds = self.forward(uIdx, iIdx, tIdx)
            preds = preds.reshape(reals.shape)
            predTensor[tIdx, uIdx, iIdx] = preds
        return predTensor


    def _get_metrics_computer(self, size):
        if self.errorMetrics is None:
            self.errorMetrics = ErrorMetrics(size, self.device)
        return self.errorMetrics


    def setup_optimizer(self):
        self.optimizer = Adam(self.parameters(), lr=self.args.lr)
        self.scheduler = lr_scheduler.ConstantLR(self.optimizer)
