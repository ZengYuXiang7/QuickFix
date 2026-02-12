import torch
from torch.nn import *


class Interaction(Module):

    def __init__(self, config):
        super().__init__()

    def forward(self, dot_embeds):
        return torch.sum(dot_embeds, dim=-1)


class AttnLSTMTimeRefiner(Module):

    def __init__(self, config):
        super().__init__()
        self.window = config.window
        self._time_linear = Linear(config.rank, config.rank)
        self.lstm = LSTM(config.rank, config.rank, batch_first=False)
        self.attn = Sequential(Linear(2 * config.rank, 1), Tanh())
        self.rainbow = torch.arange(-self.window + 1, 1).reshape(1, -1).to(config.device)

    def forward(self, time_embeds):
        outputs, (hs, _) = self.lstm.forward(time_embeds)
        hss = hs.repeat(time_embeds.size(0), 1, 1)
        attn = self.attn(torch.cat([outputs, hss], dim=-1))
        time_embeds = torch.sum(time_embeds * attn, dim=0)
        return self._time_linear(time_embeds)

    def to_seq_id(self, tids):
        tids = tids.reshape(-1, 1).repeat(1, self.window)
        tids += self.rainbow - 1
        tids = tids.relu().permute(1, 0)
        return tids


class WaveNetTimeRefiner(Module):

    def __init__(self, config):
        super().__init__()
        self.config = config
        self.window = config.window
        self._time_linear = Linear(config.rank, config.rank)
        self.wavenet = WaveNet(layer_size=2, stack_size=2, in_channels=config.rank, res_channels=config.rank)
        self.rainbow = torch.arange(-self.window + 1, 1).reshape(1, -1).to(config.device)
        self.attn = Sequential(Linear(2 * config.rank, 1), Tanh())

    def forward(self, time_embeds):
        # [bs, window, rank]
        outputs = self.wavenet(time_embeds)
        # hs size
        hs_size = outputs.shape[1]
        # query: [bs, 1, rank]
        queries = time_embeds[:, -1, :].unsqueeze(1).repeat(1, hs_size, 1)
        attn = self.attn(torch.cat([outputs, queries], dim=-1))
        time_embeds = torch.sum(outputs * attn, dim=1)
        return self._time_linear(time_embeds)

    def to_seq_id(self, tids):
        tids = tids.reshape(-1, 1).repeat(1, self.config.window)
        tids += self.rainbow - 1
        tids = tids.relu()
        return tids


class MLPTimeRefiner(Module):
    def __init__(self, config):
        super().__init__()
        self.config = config
        self.window = config.window
        self._time_linear = Linear(config.rank, config.rank)
        self.context = Sequential(
            Linear(self.window * config.rank, config.rank),
            LayerNorm(config.rank),
            ReLU(),
            Linear(config.rank, config.rank)
        )

        self.rainbow = torch.arange(-self.window + 1, 1).reshape(1, -1).to(config.device)
        self.attn = Sequential(Linear(2 * config.rank, 1), Tanh())
        self.downsample = Sequential(Linear(2 * config.rank, config.rank))

    def forward(self, time_embeds):
        bs, window, rank = time_embeds.size()

        ## residual
        time_res = time_embeds[:, -1, :]

        ## attention score
        query = time_embeds.reshape(bs, -1)
        local_context = self.context(query)
        local_context = local_context.unsqueeze(1).repeat(1, window, 1)
        query = torch.cat([time_embeds, local_context], dim=-1)
        attn_score = self.attn(query)

        ## Attention Weighting
        attn_times = torch.sum(time_embeds * attn_score, dim=1)

        # Cat
        time_embeds = torch.cat([time_res, attn_times], dim=-1)
        time_embeds = self.downsample(time_embeds)
        # Post Linear
        return time_embeds

    def to_seq_id(self, tids):
        tids = tids.reshape(-1, 1).repeat(1, self.config.window)
        tids += self.rainbow - 1
        tids = tids.relu()
        return tids


class BaseModel(Module):

    def __init__(self, config):
        super().__init__()
        self.config = config
        self._user_embeds = Sequential(Embedding(config.num_users + 1, config.rank))
        self._serv_embeds = Sequential(Embedding(config.num_servs + 1, config.rank))

        self._refiner = MLPTimeRefiner(config)
        self._time_embeds = Sequential(
                Embedding(config.num_times + config.window + 1, config.rank),
            self._refiner
        )

        self.interaction = Interaction(config)


    def user_embeds(self, userIdx):
        return self._user_embeds(userIdx)

    def serv_embeds(self, servIdx):
        return self._serv_embeds(servIdx)

    def time_embeds(self, timeIdx):
        # time_embeds: [window, bs, rank]
        tids = self._refiner.to_seq_id(timeIdx + self.config.window)
        time_embeds = self._time_embeds(tids)
        return time_embeds


