# coding : utf-8
# Author : yuxiang Zeng
import argparse
import os
import numpy as np
import torch
import torch as t

from modules.online.lightnestle.data import SequentialTensorDataModule
from modules.online.lightnestle.LightNMMF import LightTC
from utils import EarlyStopMonitor
from utils.logger import Logger
from tqdm import trange
from time import time
global logger


def ErrMetrics(true, pred):
    nonzeroIdx = true.nonzero()
    true = true[nonzeroIdx]
    pred = pred[nonzeroIdx]
    ER = np.sqrt(np.sum((true - pred) ** 2)) / np.sqrt(np.sum(true ** 2))
    NMAE = np.sum(np.abs(true - pred)) / np.sum(true)
    return ER, NMAE


def run(runid, args):
    training_time = 0.
    seqset = SequentialTensorDataModule(args)
    model = LightTC(args).to(args.device)
    model.compile()
    criterion = t.nn.MSELoss().to(args.device)

    globalPreds, globalLabels = [], []
    stagewise_nmaes, stagewise_ers = [], []
    seqset.reset()
    stage = 0
    starttime = time()
    while seqset.move_next():
        trainLoader, valLoader, testLoader = seqset.get_loaders()

        optim_tc = t.optim.RMSprop(model.tensor_base.parameters(), lr=0.01, weight_decay=1e-5)
        optim_tf = t.optim.RMSprop(model.transfer.parameters(), lr=0.001, weight_decay=1e-5)
        # Tensor Completion
        monitor = EarlyStopMonitor(args.patience, min_epoch=5)
        model.transfer.eval()
        model.tensor_base.train()
        iter_round = args.tc_iter if stage > 5 else args.tc_iter + 10
        for epoch in trange(iter_round, desc=f'Stage {stage}', disable=True):
            t1 = time()
            for trainBatch in trainLoader:
                tIdx, rIdx, cIdx, mVal = trainBatch
                tIdx, rIdx, cIdx, mVal = tIdx.to(args.device), rIdx.to(args.device), cIdx.to(args.device), mVal.to(args.device)
                pred = model.forward(rIdx, cIdx, tIdx)
                pred = pred.reshape(mVal.shape)
                loss = criterion(pred, mVal)
                optim_tc.zero_grad()
                loss.backward()
                optim_tc.step()
            t2 = time()
            training_time += t2 -t1
            losses = []
            for validBatch in valLoader:
                tIdx, rIdx, cIdx, mVal = validBatch
                tIdx, rIdx, cIdx, mVal = tIdx.to(args.device), rIdx.to(args.device), cIdx.to(args.device), mVal.to(args.device)
                pred = model.forward(rIdx, cIdx, tIdx)
                pred = pred.reshape(mVal.shape)
                loss = criterion(pred, mVal)
                losses.append(loss.item())
            monitor.track(epoch, model.tensor_base.state_dict(), np.mean(losses))
            # print(f'Stage{stage + 1} TC Epoch{epoch + 1} : {np.mean(losses):.5f}')
            if monitor.early_stop():
                model.tensor_base.load_state_dict(monitor.params)

        model.transfer.train()
        model.tensor_base.eval()

        monitor = EarlyStopMonitor(args.patience, min_epoch=5)
        iter_round = args.tf_iter if stage < 60 else args.tf_iter
        for epoch in range(iter_round):
            t1 = time()
            for trainBatch in trainLoader:
                tIdx, rIdx, cIdx, mVal = trainBatch
                tIdx, rIdx, cIdx, mVal = tIdx.to(args.device), rIdx.to(args.device), cIdx.to(args.device), mVal.to(args.device)
                pred = model.forward(rIdx, cIdx, tIdx)
                pred = pred.reshape(mVal.shape)
                loss = criterion(pred, mVal)
                optim_tf.zero_grad()
                loss.backward()
                optim_tf.step()
            t2 = time()
            training_time += t2 - t1
            losses = []
            for validBatch in valLoader:
                tIdx, rIdx, cIdx, mVal = validBatch
                tIdx, rIdx, cIdx, mVal = tIdx.to(args.device), rIdx.to(args.device), cIdx.to(args.device), mVal.to(args.device)
                pred = model.forward(rIdx, cIdx, tIdx)
                pred = pred.reshape(mVal.shape)
                loss = criterion(pred, mVal)
                losses.append(loss.item())
            monitor.track(epoch, model.transfer.state_dict(), np.mean(losses))
            # print(f'Stage{stage + 1} TF Epoch{epoch + 1} : {np.mean(losses):.5f}')
            if monitor.early_stop():
                model.transfer.load_state_dict(monitor.params)

        preds = []
        reals = []
        with torch.no_grad():
            model.tensor_base.eval()
            model.transfer.eval()
            for testBatch in testLoader:
                tIdx, rIdx, cIdx, mVal = testBatch
                tIdx, rIdx, cIdx, mVal = tIdx.to(args.device), rIdx.to(args.device), cIdx.to(args.device), mVal.to(args.device)
                pred = model.forward(rIdx, cIdx, tIdx)
                pred = pred.reshape(mVal.shape)
                reals += mVal.cpu().numpy().tolist()
                preds += pred.cpu().numpy().tolist()
                globalPreds += mVal.cpu().numpy().tolist()
                globalLabels += pred.cpu().numpy().tolist()

        reals = np.array(reals)
        preds = np.array(preds)
        stageER, stageNMAE = ErrMetrics(reals, preds)
        stagewise_ers += [stageER]
        stagewise_nmaes += [stageNMAE]
        model.update()
        stage += 1
        endtime = time()
        log.only_print(f'Stage={stage}, NRMSE={stageER:.4f}, NMAE={stageNMAE:.4f} Time={endtime - starttime : .2f}s')

    globalLabels = np.array(globalLabels)
    globalPreds = np.array(globalPreds)
    GlobalER, GlobalNMAE = ErrMetrics(globalLabels, globalPreds)
    training_time /= stage
    update_time = training_time / stage
    return GlobalER, GlobalNMAE, training_time, update_time


def main(args):
    RunNMAEs, RunERs = [], []
    for runid in range(args.rounds):
        ER, NMAE, training_time, update_time = run(runid, args)
        RunNMAEs += [NMAE]
        RunERs += [ER]
        log(f'Round GNAME={np.mean(NMAE):.4f}, Round GNRMSE={np.mean(ER):.4f}, training_time={training_time:.4f}, update_time={update_time:.4f}')
    log(f'Run NAME={np.mean(RunNMAEs):.4f}, Run NRMSE={np.mean(RunERs):.4f}')


def makedir(path):
    path = path.strip()
    path = path.rstrip("\\")
    isExists = os.path.exists(path)
    if not isExists:
        os.makedirs(path)
        return True
    return False


if __name__ == '__main__':
    parser = argparse.ArgumentParser()
    parser.add_argument('--dataset', type=str, default='geant')
    parser.add_argument('--device', type=str, default='cuda')
    parser.add_argument('--batchsize', type=int, default=128)
    parser.add_argument('--dim', type=int, default=20)
    parser.add_argument('--users', type=int, default=23)
    parser.add_argument('--items', type=int, default=23)
    parser.add_argument('--times', type=int, default=10000)
    parser.add_argument('--window', type=int, default=200)
    parser.add_argument('--model_window', type=int, default=48)
    parser.add_argument('--density', type=float, default=0.15)
    parser.add_argument('--tc_iter', type=int, default=10)
    parser.add_argument('--tf_iter', type=int, default=10)
    parser.add_argument('--rounds', type=int, default=1)
    parser.add_argument('--patience', type=int, default=5)
    parser.add_argument('--quantile', type=int, default=99)
    parser.add_argument('--attention', type=bool, default=True)
    parser.add_argument('--model', type=str, default='LightNestle')

    args = parser.parse_args()
    os.makedirs('./results/LightNestle', exist_ok=True)
    makedir('./results/LightNestle/')

    from utils.plotter import MetricsPlotter
    log_filename = f'Model_{args.model}_Dataset_{args.dataset}_D{args.density:.3f}_R{args.dim}'
    plotter = MetricsPlotter(log_filename, args)
    log = Logger(log_filename, plotter, args)
    main(args)

