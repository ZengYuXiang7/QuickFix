import copy
import torch
from torch.nn import *
from modules.online.quickfix.tensor.base_model import BaseModel
from modules.online.quickfix.tensor.params_net import ParamsNet, TimeExtender
from utils import to_device


class NeuSeqTC(Module):

    def __init__(self, config):
        super().__init__()
        self.online_embed_cache = None
        self.offline_embed_cache = None
        self.config = config
        self.curr_model = BaseModel(config)
        self.prev_model = copy.deepcopy(self.curr_model)
        self.transfer = ParamsNet(config)
        self.extender = TimeExtender(config)
        self.reset_cache()

    def get_embeddings(self, timeIdx, userIdx, servIdx):
        bs = timeIdx.size(0)
        if bs > self.config.num_users:
            readIdx = torch.arange(self.config.num_users).to(self.config.device)
            curr_user = self.curr_model.user_embeds(readIdx)
            prev_user = self.prev_model.user_embeds(readIdx)
            user_embeds = self.transfer.forward(prev_user, curr_user, select='user')
            user_embeds = user_embeds[userIdx]
        else:
            curr_user = self.curr_model.user_embeds(userIdx)
            prev_user = self.prev_model.user_embeds(userIdx)
            user_embeds = self.transfer.forward(prev_user, curr_user, select='user')

        if bs > self.config.num_servs:
            readIdx = torch.arange(self.config.num_servs).to(self.config.device)
            curr_serv = self.curr_model.serv_embeds(readIdx)
            prev_serv = self.prev_model.serv_embeds(readIdx)
            serv_embeds = self.transfer.forward(prev_serv, curr_serv, select='serv')
            serv_embeds = serv_embeds[servIdx]
        else:
            curr_serv = self.curr_model.serv_embeds(servIdx)
            prev_serv = self.prev_model.serv_embeds(servIdx)
            serv_embeds = self.transfer.forward(prev_serv, curr_serv, select='serv')

        readIdx = torch.arange(self.config.num_times).to(self.config.device)
        curr_time = self.curr_model.time_embeds(readIdx)
        prev_time = self.prev_model.time_embeds(readIdx)
        time_embeds = self.transfer.forward(prev_time, curr_time, select='time')[timeIdx]

        return user_embeds, serv_embeds, time_embeds

    def reset_cache(self):
        self.offline_embed_cache = {
            'user': torch.zeros(self.config.num_users, self.config.rank),
            'serv': torch.zeros(self.config.num_servs, self.config.rank),
            'time': torch.zeros(self.config.num_times, self.config.rank),
            'active': False
        }
        self.online_embed_cache = {
            'user': torch.zeros(self.config.num_users, self.config.rank),
            'serv': torch.zeros(self.config.num_servs, self.config.rank),
            'time': torch.zeros(self.config.num_times, self.config.rank),
            'active': False
        }

    @torch.no_grad()
    def setup_cache(self, select='current'):
        userIdx = torch.arange(self.config.num_users)
        servIdx = torch.arange(self.config.num_servs)
        timeIdx = torch.arange(self.config.num_times)
        userIdx, servIdx, timeIdx = to_device((userIdx, servIdx, timeIdx), self.config.device)

        user_embeds, serv_embeds, time_embeds = self.get_embeddings(timeIdx, userIdx, servIdx)
        if select == 'current':
            self.offline_embed_cache['user'] = user_embeds
            self.offline_embed_cache['serv'] = serv_embeds
            self.offline_embed_cache['time'] = time_embeds
            self.offline_embed_cache['active'] = True
        elif select == 'predict':
            in_size = self.config.num_preds
            extended_time_embeds = self.extender.forward(time_embeds[-in_size:], time_embeds[-in_size:])
            self.online_embed_cache['user'] = user_embeds
            self.online_embed_cache['serv'] = serv_embeds
            self.online_embed_cache['time'] = extended_time_embeds
            self.online_embed_cache['active'] = True

    def forward(self, timeIdx, userIdx, servIdx):
        if self.offline_embed_cache['active']:
            user_embeds = self.offline_embed_cache['user'][userIdx]
            serv_embeds = self.offline_embed_cache['serv'][servIdx]
            time_embeds = self.offline_embed_cache['time'][timeIdx]
        else:
            user_embeds, serv_embeds, time_embeds = self.get_embeddings(timeIdx, userIdx, servIdx)
        dot_embeds = user_embeds * serv_embeds * time_embeds
        preds = self.curr_model.interaction(dot_embeds).squeeze().sigmoid()
        return {"preds": preds, "hidden": dot_embeds}

    def update(self):
        # 重叠部分的时间嵌入
        self.prev_model = copy.deepcopy(self.curr_model)
        shift_time_embeds = self.prev_model._time_embeds[0].weight[self.config.num_offsets:]

        # 非重叠的时间嵌入
        mean_time_embeds = torch.mean(shift_time_embeds, dim=0, keepdim=True).repeat(self.config.num_offsets, 1)
        init_time_embeds = torch.cat([shift_time_embeds, mean_time_embeds], dim=0)
        self.curr_model._time_embeds[0] = Embedding.from_pretrained(init_time_embeds, freeze=False)


    def predict_forward(self, timeIdx, userIdx, servIdx):
        align_loss = 0
        if self.online_embed_cache['active']:
            user_embeds = self.online_embed_cache['user'][userIdx]
            serv_embeds = self.online_embed_cache['serv'][servIdx]
            time_embeds = self.online_embed_cache['time'][timeIdx]
        else:
            curr_user = self.curr_model.user_embeds(userIdx)
            prev_user = self.prev_model.user_embeds(userIdx)
            user_embeds = self.transfer.forward(prev_user, curr_user, select='user')

            curr_serv = self.curr_model.serv_embeds(servIdx)
            prev_serv = self.prev_model.serv_embeds(servIdx)
            serv_embeds = self.transfer.forward(prev_serv, curr_serv, select='serv')

            readIdx = torch.arange(self.config.num_times).to(self.config.device)
            curr_time = self.curr_model.time_embeds(readIdx)
            prev_time = self.prev_model.time_embeds(readIdx)
            fuse_time = self.transfer.forward(prev_time, curr_time, select='time')

            if self.config.extender:
                # 通过Time Extender预测未来时间点的时间嵌入
                in_size = self.config.num_preds
                align_bs = 8
                extended_time_embeds = self.extender.forward(fuse_time[-in_size:], fuse_time[-in_size:])
                time_embeds = extended_time_embeds[timeIdx]

                # 通过时间轴对齐损失来增强时间轴预测模型的泛化能力
                roffset = torch.randint(0, self.config.num_times - 2 * in_size + 1, size=(align_bs, 1)).to(self.config.device)
                past_input = torch.stack([fuse_time[startIdx:endIndex] for startIdx, endIndex in zip(roffset, roffset+in_size)], dim=0)
                pred_time_embeds = self.extender.forward(past_input, past_input)
                real_time_embeds = torch.stack([fuse_time[startIdx:endIndex] for startIdx, endIndex in zip(roffset+in_size, roffset+in_size*2)], dim=0)
                align_loss = torch.norm(real_time_embeds - pred_time_embeds, p=2) / align_bs
            else:
                time_embeds = fuse_time[timeIdx]
                align_loss = 0
        dot_embeds = user_embeds * serv_embeds * time_embeds
        preds = self.curr_model.interaction(dot_embeds).squeeze().sigmoid()
        return {"preds": preds, "hidden": dot_embeds, "align_loss": align_loss}
