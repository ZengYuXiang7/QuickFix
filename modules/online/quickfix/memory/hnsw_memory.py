import time
import faiss
import numpy as np
import torch
from modules.online.quickfix.memory.base_memory import ErrorCompensation


class IndexHamHNSW:

    def __init__(self, config):
        nbits = 64
        self.encoder = faiss.IndexLSH(config.rank, nbits)
        self.innerIndex = faiss.IndexBinaryHNSW(nbits, 32)

    def train(self, hidden):
        self.encoder.train(hidden)

    def add(self, hidden):
        codes = self.encoder.sa_encode(hidden)
        self.innerIndex.train(codes)
        self.innerIndex.add(codes)

    def search(self, hidden, topk):
        codes = self.encoder.sa_encode(hidden)
        return self.innerIndex.search(codes, topk)


class IndexHamHNSWErrorCompensation(ErrorCompensation):

    def __init__(self, config):
        super().__init__(config)
        self.config = config
        self.clear()
        self.perfs = []

    def append(self, hidden, target, predict):
        # hidden as tensors
        hidden = hidden.detach().cpu().numpy()
        target = target.detach().cpu().numpy()
        self.hiddens.append(hidden)
        self.targets.append(target)
        # self.hiddens[self.idx:self.idx+len(hidden)] = hidden
        # self.targets[self.idx:self.idx+len(target)] = target
        # self.idx += len(hidden)

    def set_ready(self):
        self.ready_hiddens = np.vstack(self.hiddens)
        self.ready_targets = np.concatenate(self.targets)

        t1 = time.time()
        self.index.train(self.ready_hiddens)
        self.index.add(self.ready_hiddens)
        t2 = time.time()
        # print('index train and add time:', t2 - t1)
        # self.index.train(self.hiddens)
        # self.index.add(self.hiddens)

    def set_start(self, train_length):
        # self.hiddens = np.zeros((train_length, self.config.rank))
        # self.targets = np.zeros((train_length, ))
        # self.idx = 0
        return True

    def clear(self):
        self.index = IndexHamHNSW(self.config)
        self.hiddens = []
        self.targets = []
        self.ready_hiddens = None
        self.ready_targets = None

    def correction(self, hidden, k):
        hidden = hidden.detach().cpu().numpy()
        dists, I = self.index.search(hidden, k)

        compensation = np.zeros(len(hidden), dtype=np.float32)
        lmdas = np.zeros_like(compensation, dtype=np.float32)

        method = getattr(self.config, "retrieved_method", "softmax")
        # 可选：softmax 温度，不配就用 1.0
        temperature = float(getattr(self.config, "softmax_temperature", 1.0))

        for i in range(len(lmdas)):
            lmdas[i] = self.config.lmda

            dist = dists[i]  # shape (k,)
            thr = (dist[0] + dist[-1]) / 2.0
            mask = dist <= thr

            selected = self.ready_targets[I[i, :k]][mask]  # (m,)
            selected_dist = dist[:k][mask].astype(np.float32)  # (m,)

            if selected.size == 0:
                compensation[i] = 0.0
                continue

            if method == "mean":
                compensation[i] = np.mean(selected.astype(np.float32))
            else:
                # dist 越小权重越大：softmax(-dist/T)
                T = max(temperature, 1e-6)
                w = _softmax(-selected_dist / T)  # (m,)
                compensation[i] = np.sum(selected.astype(np.float32) * w.astype(np.float32))

        return torch.from_numpy(compensation).to(self.config.device), torch.from_numpy(lmdas).to(self.config.device)


def _softmax(x, axis=-1):
    x = x - np.max(x, axis=axis, keepdims=True)  # 数值稳定
    e = np.exp(x)
    return e / (np.sum(e, axis=axis, keepdims=True) + 1e-12)