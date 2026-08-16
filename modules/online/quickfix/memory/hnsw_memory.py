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

    def append(self, hidden, target, predict):
        hidden = hidden.detach().cpu().numpy()
        target = target.detach().cpu().numpy()
        self.hiddens.append(hidden)
        self.targets.append(target)

    def set_ready(self):
        self.ready_hiddens = np.vstack(self.hiddens)
        self.ready_targets = np.concatenate(self.targets)
        self.index.train(self.ready_hiddens)
        self.index.add(self.ready_hiddens)

    def set_start(self, train_length):
        return True

    def clear(self):
        self.index = IndexHamHNSW(self.config)
        self.hiddens = []
        self.targets = []
        self.ready_hiddens = None
        self.ready_targets = None

    def correction(self, hidden, k):
        hidden = hidden.detach().cpu().numpy()
        return self.correction_from_numpy(hidden, k)

    def correction_from_numpy(self, hidden, k):
        distances, indices = self.index.search(hidden, k)
        lmdas = np.full(len(hidden), self.config.lmda, dtype=np.float32)

        if self.config.retrieved_method == "mean":
            thresholds = (distances[:, 0] + distances[:, -1]) / 2.0
            selected_mask = distances <= thresholds[:, None]
            selected_targets = self.ready_targets[indices].astype(np.float32)
            compensation = np.sum(
                selected_targets * selected_mask,
                axis=1,
                dtype=np.float32,
            )
            compensation /= np.sum(
                selected_mask,
                axis=1,
                dtype=np.float32,
            )
        else:
            compensation = np.zeros(len(hidden), dtype=np.float32)
            temperature = float(self.config.softmax_temperature)
            for query_index in range(len(hidden)):
                distance = distances[query_index]
                threshold = (distance[0] + distance[-1]) / 2.0
                selected_mask = distance <= threshold
                selected_targets = self.ready_targets[indices[query_index]][
                    selected_mask
                ].astype(np.float32)
                selected_distances = distance[selected_mask].astype(np.float32)
                weights = _softmax(-selected_distances / temperature)
                compensation[query_index] = np.sum(
                    selected_targets * weights.astype(np.float32)
                )

        return torch.from_numpy(compensation).to(self.config.device), torch.from_numpy(lmdas).to(self.config.device)


def _softmax(x, axis=-1):
    x = x - np.max(x, axis=axis, keepdims=True)
    e = np.exp(x)
    return e / (np.sum(e, axis=axis, keepdims=True) + 1e-12)
