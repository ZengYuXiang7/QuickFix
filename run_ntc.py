import os
import argparse
import time
import numpy as np
import torch as t

from utils.data import DataModule
from utils.early_stopper import EarlyStopMonitor
import collections
from modules.offline import get_model


from utils.logger import Logger
from utils.common import set_seed

t.backends.cudnn.benchmark = True


def RunOnce(args, runId, runHash):

    seed = runId + args.seed
    set_seed(seed)

    # Initialize
    model = get_model(args).to(args.device)
    model.setup_optimizer()
    dataModule = DataModule(args, seed=seed)
    monitor = EarlyStopMonitor(args.patience)

    ################
    # Train MetaTC #
    ################
    expected_ckpt_name = f"{args.dataset}_d{args.density}_{args.model}_r{args.rank}_s{seed}.pt"
    saved_model_path = os.path.join("./saved/ntc", expected_ckpt_name)

    if os.path.exists(saved_model_path):
        model.load_state_dict(t.load(saved_model_path))
        log(f"Loaded {saved_model_path}")
        monitor.params = model.state_dict()

    else:
        for epoch in range(args.epochs):
            epoch_loss = model.train_one_epoch(dataModule.trainLoader())
            vNRMSE, vNMAE = model.valid_one_epoch(dataModule.validLoader())
            monitor.track(epoch, model.state_dict(), vNRMSE)

            if epoch % args.verbose == 0:
                log.only_print(f"Round={runId} Epoch={epoch:02d} Loss={epoch_loss:.4f} vNMAE={vNMAE:.4f} vNRMSE={vNRMSE:.4f} ")

            if monitor.early_stop():
                break

        # t.save(monitor.params, saved_model_path)

    # Test
    model.load_state_dict(monitor.params)
    tNRMSE, tNMAE = model.test_one_epoch(dataModule.testLoader())
    log(f"Run={runId} NRMSE={tNRMSE:.4f} NMAE={tNMAE:.4f}")

    return {
        'NMAE': tNMAE,
        'NRMSE': tNRMSE,
    }


def RunExperiments(args):

    metrics = collections.defaultdict(list)

    for runId in range(args.rounds):
        runHash = int(time.time())
        results = RunOnce(args, runId, runHash)

        for key in results:
            metrics[key].append(results[key])

    log('*' * 10 + 'Experiment Results:' + '*' * 10)
    for key in metrics:
        log(f'{key}: {np.mean(metrics[key]):.4f} ± {np.std(metrics[key]):.4f}')


if __name__ == '__main__':
    parser = argparse.ArgumentParser()

    # Experiments
    parser.add_argument('--seed', type=int, default=0)
    parser.add_argument('--rounds', type=int, default=5)

    # MetaTC
    parser.add_argument('--rank', type=int, default=30)
    parser.add_argument('--window', type=int, default=24)
    parser.add_argument('--channels', type=int, default=32)
    parser.add_argument('--model', type=str, default='LTP')
    parser.add_argument('--eps', type=float, default=0)

    # LEFT
    parser.add_argument('--narys', type=int, default=2)
    parser.add_argument('--beam', type=int, default=50)
    parser.add_argument('--curr', type=int, default=40)
    parser.add_argument('--qtype', type=list, default=['user', 'item'])
    parser.add_argument('--ktype', type=list, default=['time'])

    # Dataset
    parser.add_argument('--density', type=float, default=0.1)
    parser.add_argument('--num_users', type=int, default=12)
    parser.add_argument('--num_items', type=int, default=12)
    parser.add_argument('--num_times', type=int, default=48000)
    parser.add_argument('--dataset', type=str, default='abilene')

    # Training
    parser.add_argument('--bs', type=int, default=4096)
    parser.add_argument('--lr', type=float, default=2e-3)
    parser.add_argument('--epochs', type=int, default=100)
    parser.add_argument('--patience', type=int, default=5)
    parser.add_argument('--verbose', type=int, default=10)
    parser.add_argument('--device', type=str, default='cuda')
    parser.add_argument('--amp', type=bool, default=False)

    args = parser.parse_args()

    # logger plotter
    exper_detail = f"Dataset : {args.dataset.upper()}, Model : {args.model}, Density : {args.density}, Bs : {args.bs}, Rank : {args.rank}, "
    log_filename = f'Model_{args.model}_{args.dataset}_D{args.density:.3f}_R{args.rank}'
    print(log_filename)
    log = Logger(log_filename, exper_detail, args)
    args.log = log
    # args.tc_epochs = args.tf_epochs = args.pt_epochs = 1
    # args.num_slots = 1000
    log(str(args))
    
    # Run Experiments
    RunExperiments(args=args)

