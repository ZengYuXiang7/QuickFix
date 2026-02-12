
import torch as t
from torch.nn import *
from torch.nn import functional as F


# From ResMLP
class ResMLPMixer(Module):

    def __init__(self, dim, depth):
        super(ResMLPMixer, self).__init__()

        self.hori_mix = Linear(dim, dim)
        self.vert_mix = Linear(depth, depth)
        self.linear = Linear(dim, dim)

    def forward(self, x:t.Tensor):
        res = x
        x = self.hori_mix(x) # type:t.Tensor
        x = F.relu(x)
        x = x + res
        x = self.vert_mix(x.permute(0, 2, 1))
        x = F.relu(x)
        x = x.permute(0, 2, 1)
        x = x + res
        return x


class AttentiveLSTM(Module):

    def __init__(self, config):
        super(AttentiveLSTM, self).__init__()
        self.window = 8
        self.lstm = LSTM(config.rank, config.rank, batch_first=False)
        self.rainbow = t.arange(-self.window + 1, 1).reshape(1, -1).to(config.device)
        self.attn = Sequential(Linear(2 * config.rank, 1), Tanh())

    def to_seq_id(self, tids):
        tids = tids.reshape(-1, 1).repeat(1, self.window)
        tids += self.rainbow
        tids = tids.relu().permute(1, 0)
        return tids

    def forward(self, embeds):
        idx = t.arange(embeds.size(0)).to(embeds.device)
        local_time_embeds = embeds[self.to_seq_id(idx)]
        outputs, (hs, cs) = self.lstm.forward(local_time_embeds)
        hss = hs.repeat(self.window, 1, 1)
        attn = self.attn(t.cat([outputs, hss], dim=-1))
        time_embeds = t.sum(attn * outputs, dim=0)
        return time_embeds


# From Attention Free Transformer
class TimeMixer(Module):

    def __init__(self, config):
        super(TimeMixer, self).__init__()
        dim = config.rank
        self.fc_q = Linear(dim, dim)
        self.fc_k = Linear(dim, dim)
        self.fc_v = Linear(dim, dim)
        self.dim = dim
        self.sigmoid = Sigmoid()
        self.linear = Linear(dim, dim)

    def forward(self, prev, curr):
        # Current : Query
        # Previous: Key=Value
        if len(prev.shape) == 2:
            prev = prev.unsqueeze(0)
            curr = curr.unsqueeze(0)

        bs, n, dim = curr.shape
        q = self.fc_q(curr)
        k = self.fc_k(prev).view(1, bs, n, dim)
        v = self.fc_v(prev).view(1, bs, n, dim)

        numerator = t.sum(t.exp(k) * v, dim=2)
        denominator = t.sum(t.exp(k), dim=2)

        out = (numerator / denominator)
        out = self.sigmoid(q) * (out.permute(1, 0, 2))
        out = out.squeeze()
        out = self.linear(out)

        return (out).squeeze()


class ParamsTransfer(Module):

    def __init__(self, config):
        super(ParamsTransfer, self).__init__()
        self.mixer = ResMLPMixer(config.rank, 4)

    def forward(self, prev_weight, curr_weight):
        dot = curr_weight * prev_weight
        sub = curr_weight - prev_weight
        input = t.stack([prev_weight, curr_weight, dot, sub], dim=1)
        out = self.mixer(input)
        out = out.mean(dim=1)
        return out


class ParamsNet(Module):

    def __init__(self, config):
        super(ParamsNet, self).__init__()

        self.user_transfer = ParamsTransfer(config)
        self.item_transfer = ParamsTransfer(config)
        self.time_transfer = TimeMixer(config)

    def forward(self, prev_weight, curr_weight, select):
        if select == 'user':
            return self.user_transfer.forward(prev_weight, curr_weight)
        elif select == 'serv':
            return self.item_transfer.forward(prev_weight, curr_weight)
        elif select == 'time':
            # return self.time_transfer.forward(prev_weight, curr_weight)
            return curr_weight


class TimeExtender(Module):

    def __init__(self, config):
        super(TimeExtender, self).__init__()

        self.mixer1 = TimeMixer(config)
        self.post1 = Sequential(LayerNorm(config.rank, config.rank), ReLU())
        self.mixer2 = TimeMixer(config)
        self.fuser = Linear(3 * config.rank, config.rank)

    def forward(self, prev, curr):
        curr1 = self.mixer1(prev, curr)
        curr1 = self.post1(curr1)
        curr2 = self.mixer2(prev, curr1)
        return curr2