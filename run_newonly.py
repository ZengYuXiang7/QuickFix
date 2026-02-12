import argparse
import os

import numpy as np
import torch
import torch as t

from modules.online.online_ltp import LTP
from modules.online.lightnestle.data import SequentialTensorDataModule
from tqdm import trange, tqdm
from utils.early_stopper import EarlyStopMonitor
from time import time

from utils.logger import Logger

global logger

def ErrMetrics(true, pred):
    nonzeroIdx = true.nonzero()
    true = true[nonzeroIdx]
    pred = pred[nonzeroIdx]
    ER = np.sqrt(np.sum((true - pred) ** 2)) / np.sqrt(np.sum(true ** 2))
    NMAE = np.sum(np.abs(true - pred)) / np.sum(true)
    return ER, NMAE



def run(runid, args):
    seqset = SequentialTensorDataModule(args)
    criterion = t.nn.MSELoss().to(args.device)
    training_time = 0.
    globalPreds, globalLabels = [], []
    stagewise_nmaes, stagewise_ers = [], []
    seqset.reset()
    stage = 0
    starttime = time()
    while seqset.move_next():
        stage += 1
        trainLoader, valLoader, testLoader = seqset.get_loaders()
        # print(len(trainLoader.dataset))
        # continue
        model = LTP(args).to(args.device)
        model.compile()
        optim_tc = t.optim.Adam(model.parameters(), lr=0.001, weight_decay=1e-5)
        # Tensor Completion
        monitor = EarlyStopMonitor(args.patience, min_epoch=5)
        model.train()
        iter_round = args.tc_iter if stage > 5 else args.tc_iter + 20
        for epoch in trange(iter_round, desc=f'Stage {stage}', disable=True):
            t1 = time()
            model.train()
            for trainBatch in tqdm(trainLoader, desc="Training", disable=True):
                tIdx, rIdx, cIdx, mVal = trainBatch
                tIdx, rIdx, cIdx, mVal = tIdx.to(args.device), rIdx.to(args.device), cIdx.to(args.device), mVal.to(args.device)
                pred = model.forward(rIdx, cIdx, tIdx)
                pred = pred.reshape(mVal.shape)
                loss = criterion(pred, mVal)
                optim_tc.zero_grad()
                loss.backward()
                optim_tc.step()
            t2 = time()
            training_time += t2 - t1
            model.eval()
            losses = []
            for validBatch in tqdm(valLoader, desc="Evaluating", disable=True):
                tIdx, rIdx, cIdx, mVal = validBatch
                tIdx, rIdx, cIdx, mVal = tIdx.to(args.device), rIdx.to(args.device), cIdx.to(args.device), mVal.to(args.device)
                pred = model.forward(rIdx, cIdx, tIdx)
                pred = pred.reshape(mVal.shape)
                loss = criterion(pred, mVal)
                losses.append(loss.item())
            monitor.track(epoch, model.state_dict(), np.mean(losses))
            if monitor.early_stop():
                model.load_state_dict(monitor.params)

        preds = []
        reals = []
        with torch.no_grad():
            model.eval()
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
        endtime = time()
        log.only_print(f'Stage={stage}, NRMSE={stageER:.4f}, NMAE={stageNMAE:.4f} Time={endtime - starttime : .2f}s')
        print(training_time)

    globalLabels = np.array(globalLabels)
    globalPreds = np.array(globalPreds)
    GlobalER, GlobalNMAE = ErrMetrics(globalLabels, globalPreds)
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
    parser.add_argument('--tc_iter', type=int, default=100)
    parser.add_argument('--tf_iter', type=int, default=5)
    parser.add_argument('--rounds', type=int, default=1)
    parser.add_argument('--patience', type=int, default=5)
    parser.add_argument('--quantile', type=int, default=99)
    parser.add_argument('--attention', type=bool, default=True)
    parser.add_argument('--model', type=str, default='NewOnly')
    parser.add_argument('--epochs', type=int, default=20)

    args = parser.parse_args()
    os.makedirs('./results/NewOnly', exist_ok=True)

    from utils.plotter import MetricsPlotter
    log_filename = f'Model_{args.model}_Dataset_{args.dataset}_D{args.density:.3f}_R{args.dim}'
    plotter = MetricsPlotter(log_filename, args)
    log = Logger(log_filename, plotter, args)
    main(args)
