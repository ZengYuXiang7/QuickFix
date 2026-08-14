import torch
from torch.nn import *
from torch.nn import functional as F
from modules.online.quickfix.tensor.seq_tc import NeuSeqTC
from utils import to_device, EarlyStopMonitor, VectorMetricComputer
from modules.online.quickfix.memory import IndexHamHNSWErrorCompensation
from time import time

class MyMSELoss(Module):
    def __init__(self):
        super().__init__()

    def forward(self, input, target):
        input = input.reshape(target.shape)
        return F.mse_loss(input, target, reduction='mean')


class QuickFix(Module):

    def __init__(self, config):
        super().__init__()
        self.config = config
        self.light_tc = NeuSeqTC(config)
        self.online_error_memory = IndexHamHNSWErrorCompensation(config)
        self.offline_error_memory = IndexHamHNSWErrorCompensation(config)
        self.criterion = MyMSELoss()
        self.to(config.device)
        self.training_time = 0.0

    def fit_offline(self, trainLoader, validLoader=None):
        # Train Tensor Completion
        monitor = EarlyStopMonitor(self.config.patience, min_epoch=5)
        optimizer_tc = torch.optim.Adam(self.light_tc.curr_model.parameters(), lr=self.config.tc_lr, weight_decay=self.config.tc_wd)
        lr_scheduler = torch.optim.lr_scheduler.CosineAnnealingWarmRestarts(optimizer_tc, T_0=3, T_mult=20, eta_min=1e-6)
        offline_training_time = 0.0
        for epoch in range(self.config.tc_epochs):
            t1 = time()
            for trainBatch in trainLoader:
                optimizer_tc.zero_grad(set_to_none=False)
                timeIdx, userIdx, servIdx, targets = to_device(trainBatch, self.config.device)
                output = self.light_tc.forward(timeIdx, userIdx, servIdx)
                loss = self.criterion(output['preds'], targets)
                loss.backward()
                torch.nn.utils.clip_grad_norm_(self.light_tc.curr_model.parameters(), max_norm=1.0)
                optimizer_tc.step()
            t2 = time()
            offline_training_time += t2 - t1
            lr_scheduler.step()
            monitor.track(epoch, self.light_tc.curr_model.state_dict(), loss.item())
            if monitor.early_stop() and monitor.params is not None:
                self.light_tc.curr_model.load_state_dict(monitor.params)
                if self.config.debug:
                    print(f"Tensor Completion: Early Stop at Epoch {epoch}, Best Epoch {monitor.epoch}")
                break

        # Train Knowledge Transfer
        monitor = EarlyStopMonitor(self.config.patience, min_epoch=5)
        optimizer_tf = torch.optim.Adam(self.light_tc.transfer.parameters(), lr=self.config.tf_lr, weight_decay=self.config.tf_wd)
        lr_scheduler = torch.optim.lr_scheduler.CosineAnnealingWarmRestarts(optimizer_tf, T_0=3, T_mult=20, eta_min=1e-6)
        for epoch in range(self.config.tf_epochs):
            t1 = time()
            for trainBatch in trainLoader:
                optimizer_tf.zero_grad(set_to_none=False)
                timeIdx, userIdx, servIdx, targets = to_device(trainBatch, self.config.device)
                output = self.light_tc.forward(timeIdx, userIdx, servIdx)
                loss = self.criterion(output['preds'], targets)
                loss.backward()
                torch.nn.utils.clip_grad_norm_(self.light_tc.transfer.parameters(), max_norm=1.0)
                optimizer_tf.step()
            t2 = time()
            offline_training_time += t2 - t1
            lr_scheduler.step()
            monitor.track(epoch, self.light_tc.transfer.state_dict(), loss.item())
            if monitor.early_stop() and monitor.params is not None:
                self.light_tc.transfer.load_state_dict(monitor.params)
                if self.config.debug:
                    print(f"Transer Module: Early Stop at Epoch {epoch}, Best Epoch {monitor.epoch}")
                break

    def fit_online(self, trainLoader):
        self.light_tc.setup_cache(select='predict')
        self.online_error_memory.set_start(train_length=len(trainLoader.dataset))

        t1 = time()
        for trainBatch in trainLoader:
            timeIdx, userIdx, servIdx, targets = to_device(trainBatch, self.config.device)
            output = self.light_tc.predict_forward(timeIdx, userIdx, servIdx)
            self.online_error_memory.append(output['hidden'], targets, output['preds'])
        t2 = time()
        self.online_error_memory.set_ready()
        t3 = time()
        self.training_time += t3 - t1
        self.light_tc.reset_cache()

        return True

    def fit_predict(self, trainLoader, validLoader, global_NMAE):
        self.config.log.only_print('Training Extender in the background')
        optimizer_pt = torch.optim.Adam(self.light_tc.extender.parameters(), lr=self.config.pt_lr, weight_decay=self.config.pt_wd)
        lr_scheduler = torch.optim.lr_scheduler.CosineAnnealingWarmRestarts(optimizer_pt, T_0=3, T_mult=20, eta_min=1e-6)
        monitor = EarlyStopMonitor(self.config.patience, min_epoch=7)
        initial_state = self.light_tc.extender.state_dict()
        torch.set_grad_enabled(False)
        self.light_tc.setup_cache(select='predict')
        initial_metrics = VectorMetricComputer(len(validLoader.dataset), self.config.device)
        for validBatch in validLoader:
            timeIdx, userIdx, servIdx, targets = to_device(validBatch, self.config.device)
            output = self.light_tc.predict_forward(timeIdx, userIdx, servIdx)
            initial_metrics.append(output['preds'], targets)
        self.light_tc.reset_cache()
        torch.set_grad_enabled(True)
        initial_res = initial_metrics.compute()
        initial_NMAE = initial_res['NMAE']  # 保存训练前的 NMAE 值

        predictor_time = 0.
        for epoch in range(self.config.pt_epochs):
            t1 = time()
            for trainBatch in trainLoader:
                optimizer_pt.zero_grad(set_to_none=False)
                timeIdx, userIdx, servIdx, targets = to_device(trainBatch, self.config.device)
                output = self.light_tc.predict_forward(timeIdx, userIdx, servIdx)
                align_loss = output['align_loss']
                loss = self.criterion(output['preds'], targets) + 0.001 * align_loss
                loss.backward()
                torch.nn.utils.clip_grad_norm_(self.light_tc.extender.parameters(), max_norm=1.0)
                optimizer_pt.step()
            t2 = time()
            predictor_time += t2 - t1
            lr_scheduler.step()
            # 评估验证集上的表现
            torch.set_grad_enabled(False)
            self.light_tc.setup_cache(select='predict')
            metrics = VectorMetricComputer(len(validLoader.dataset), self.config.device)
            for validBatch in validLoader:
                timeIdx, userIdx, servIdx, targets = to_device(validBatch, self.config.device)
                output = self.light_tc.predict_forward(timeIdx, userIdx, servIdx)
                metrics.append(output['preds'], targets)
            self.light_tc.reset_cache()
            torch.set_grad_enabled(True)
            res = metrics.compute()
            vRMSE, vNMAE = res['NRMSE'], res['NMAE']
            # 正常的早停监控
            monitor.track(epoch, self.light_tc.extender.state_dict(), vNMAE)
            if monitor.early_stop() and monitor.params is not None:
                self.light_tc.extender.load_state_dict(monitor.params)
                if self.config.debug:
                    print(f"Predict Module: Early Stop at Epoch {epoch}, Best Epoch {monitor.epoch}")
                break

        if vNMAE > initial_NMAE:
            self.light_tc.extender.load_state_dict(initial_state)

        self.config.log.only_print(f"Predict Module: Initial NMAE before training: {initial_NMAE}, Final NMAE {vNMAE}. Predict Module: Global_NMAE {global_NMAE}.")

    @torch.no_grad()
    def evaluate(self, testLoader, global_metrics, compensation, select='current', correction=False, topk=None):
        self.light_tc.setup_cache(select=select)
        if topk is None:
            local_metrics = VectorMetricComputer(len(testLoader.dataset), self.config.device)
        else:
            local_metrics = [VectorMetricComputer(len(testLoader.dataset), self.config.device) for _ in range(len(topk))]

        for testBatch in testLoader:
            timeIdx, userIdx, servIdx, targets = to_device(testBatch, self.config.device)
            output, error_memory = None, None
            if select == 'current':
                output = self.light_tc.forward(timeIdx, userIdx, servIdx)
                error_memory = self.offline_error_memory
            elif select == 'predict':
                output = self.light_tc.predict_forward(timeIdx, userIdx, servIdx)
                error_memory = self.online_error_memory

            # Error Compensation
            if correction:
                queries = output['hidden']
                # 进行一次top-10抓取，然后按照索引提取
                for i in range(len(topk)):
                    t1 = time()
                    compensates, lmdas = error_memory.correction(queries, topk[i] + 1)
                    t2 = time()

                    corrected = lmdas * compensates + (1-lmdas) * output["preds"]
                    global_metrics[i].append(corrected, targets, timeIdx, userIdx, servIdx)
                    local_metrics[i].append(corrected, targets)
                    compensation[i].append(compensates, targets, timeIdx, userIdx, servIdx)
            else:
                corrected = output["preds"]
                global_metrics.append(corrected, targets, timeIdx, userIdx, servIdx)
                local_metrics.append(corrected, targets)

        self.light_tc.reset_cache()

        if correction:
            online_results = []
            for i in range(len(topk)):
                online_results.append(local_metrics[i].compute())
            self.config.log.only_print(f"adapt time is {self.training_time:.4f} s")
            return online_results
        else:
            return local_metrics.compute()

    def fit_online_per_slice(self, trainLoader):
        self.online_perslice_error_memory = IndexHamHNSWErrorCompensation(self.config)
        self.light_tc.setup_cache(select='predict')
        for trainBatch in trainLoader:
            timeIdx, userIdx, servIdx, targets = to_device(trainBatch, self.config.device)
            output = self.light_tc.predict_forward(timeIdx, userIdx, servIdx)
            self.online_perslice_error_memory.append(output['hidden'], targets, output['preds'])
        self.online_perslice_error_memory.set_ready()
        self.light_tc.reset_cache()

    @torch.no_grad()
    def evaluate_per_slice(
        self,
        testLoader, select='current', correction=False, topk=None,
        which_memory=None,
    ):
        self.light_tc.setup_cache(select=select)
        if topk is None:
            local_metrics = VectorMetricComputer(len(testLoader.dataset), self.config.device)
        else:
            local_metrics = [VectorMetricComputer(len(testLoader.dataset), self.config.device) for _ in
                             range(len(topk))]


        for testBatch in testLoader:
            timeIdx, userIdx, servIdx, targets = to_device(testBatch, self.config.device)
            output, error_memory = None, None

            if select == 'predict':
                output = self.light_tc.predict_forward(timeIdx, userIdx, servIdx)
                error_memory = which_memory

            # Error Compensation
            if correction:
                queries = output['hidden']
                # 进行一次top-10抓取，然后按照索引提取
                for i in range(len(topk)):
                    compensates, lmdas = error_memory.correction(queries, topk[i] + 1)
                    corrected = lmdas * compensates + (1 - lmdas) * output["preds"]
                    local_metrics[i].append(corrected, targets)
            else:
                estimated = output["preds"]
                local_metrics.append(estimated, targets)

        self.light_tc.reset_cache()

        if correction:
            online_results = []
            for i in range(len(topk)):
                online_results.append(local_metrics[i].compute())
            return online_results
        else:
            return local_metrics.compute()

    def per_slice_reset(self):
        self.online_perslice_error_memory.clear()


    def update(self):
        self.light_tc.update()
        self.online_error_memory.clear()
        self.offline_error_memory.clear()
