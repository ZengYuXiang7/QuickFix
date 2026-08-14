import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import argparse
import collections
import time

import numpy as np

from datasets.noisy_seq_tensor import NoisySequentialTensorDataModule
from modules.online.quickfix.tensor.quick_fix import QuickFix
from utils.common import set_seed
from utils.logger import Logger
from utils.metrics import TensorMetricComputer


global logger


def update_progress(start_time, stageId, total_stages, config):
    progress = stageId / total_stages
    bar_width = 50
    filled_width = int(progress * bar_width)
    empty_width = bar_width - filled_width

    elapsed_time = time.time() - start_time
    if stageId == 0:
        remaining_time = 0
    else:
        remaining_time = (elapsed_time / stageId) * (total_stages - (stageId + 1))

    elapsed_time_str = time.strftime("%H:%M:%S", time.gmtime(elapsed_time))
    remaining_time_str = time.strftime("%H:%M:%S", time.gmtime(remaining_time))
    stage_text = f"Stage: {stageId}/{total_stages}"
    config.log.only_print(
        f"\rProgress {stage_text}: [{'=' * filled_width}>{' ' * empty_width}] {progress:.1%} "
        f"Elapsed: {elapsed_time_str} Remaining: {remaining_time_str}"
    )

    return True


def ExecuteOnce(config, runId):
    seqset = NoisySequentialTensorDataModule(config)
    log(
        f"Round {runId + 1}: training tensor noise {seqset.num_noisy}/"
        f"{seqset.num_train_samples} ({config.noise_ratio:.2%}), "
        f"each selected training value multiplied by "
        f"U({1.0 - config.noise_amplitude:.2f}, "
        f"{1.0 + config.noise_amplitude:.2f}) after sampling"
    )
    model = QuickFix(config)

    offline_ntc_metrics = TensorMetricComputer(
        (config.num_slots, config.num_users, config.num_servs), config.device
    )
    online_noec_metrics = TensorMetricComputer(
        (config.num_slots, config.num_users, config.num_servs), config.device
    )

    topk = [i for i in range(2, 7)]

    online_wiec_metrics = [
        TensorMetricComputer(
            (config.num_slots, config.num_users, config.num_servs), config.device
        )
        for _ in range(len(topk))
    ]
    online_coms_metrics = [
        TensorMetricComputer(
            (config.num_slots, config.num_users, config.num_servs), config.device
        )
        for _ in range(len(topk))
    ]

    stageId = 0
    startTime = time.time()

    while seqset.move_next():
        stageId += 1
        update_progress(
            startTime,
            stageId,
            config.num_slots // config.num_offsets - 2,
            config,
        )
        if stageId < 4:
            offline_ntc_metrics.reset()
            online_noec_metrics.reset()
            for i in range(len(online_wiec_metrics)):
                online_wiec_metrics[i].reset()
                online_coms_metrics[i].reset()

        # Step1: 训练离线模型，这是非在线更新尺度
        trainLoader, validLoader, testLoader = seqset.get_loaders()
        log.only_print("offline training")
        model.fit_offline(trainLoader, validLoader)
        log.only_print("offline eval")
        model.evaluate(
            testLoader,
            offline_ntc_metrics,
            None,
            select="current",
            correction=False,
            topk=None,
        )

        # Step2: 以在线误差补偿器作为在线更新尺度
        trainLoader, validLoader, testLoader = seqset.get_online_loaders()

        log.only_print("online without correction")
        model.evaluate(
            testLoader,
            online_noec_metrics,
            None,
            select="predict",
            correction=False,
            topk=None,
        )

        log.only_print("online memory appending")
        model.fit_online(trainLoader)

        log.only_print("online with correction")
        model.evaluate(
            testLoader,
            online_wiec_metrics,
            online_coms_metrics,
            select="predict",
            correction=True,
            topk=topk,
        )

        # Step3: 训练模型时间轴预测能力
        trainLoader, validLoader, testLoader = seqset.get_predictor_loaders()
        model.fit_predict(
            trainLoader, validLoader, online_noec_metrics.compute()["NMAE"]
        )

        model.update()

        offline_ntc_metrics.shift(config.num_offsets)
        online_noec_metrics.shift(config.num_offsets)
        for i in range(len(online_wiec_metrics)):
            online_wiec_metrics[i].shift(config.num_offsets)
            online_coms_metrics[i].shift(config.num_offsets)

        if stageId % config.print_freq == 0:
            noec_results = online_noec_metrics.compute()
            log.only_print(
                f"Stage {stageId}: Online NOEC NRMSE={noec_results['NRMSE']:.4f}, "
                f"NMAE={noec_results['NMAE']:.4f}"
            )
            for i in range(len(online_wiec_metrics)):
                wiec_results = online_wiec_metrics[i].compute()
                log.only_print(
                    f"Stage {stageId}: Online WIEC{topk[i]} "
                    f"NRMSE={wiec_results['NRMSE']:.4f}, "
                    f"NMAE={wiec_results['NMAE']:.4f}"
                )

    result_dicts = {
        "Cost": {
            "training_time": model.training_time,
            "update_time": model.training_time / stageId,
        },
        "offline": offline_ntc_metrics.compute(),
        "online-noec": online_noec_metrics.compute(),
    }

    log(
        f"Round {runId + 1}: Offline NTC "
        f"NRMSE={result_dicts['offline']['NRMSE']:.4f}, "
        f"NMAE={result_dicts['offline']['NMAE']:.4f} "
    )
    log(
        f"Round {runId + 1}: Online NOEC "
        f"NRMSE={result_dicts['online-noec']['NRMSE']:.4f}, "
        f"NMAE={result_dicts['online-noec']['NMAE']:.4f} "
    )
    for i in range(len(online_wiec_metrics)):
        online_results = online_wiec_metrics[i].compute()
        log(
            f"Round {runId + 1}: Online WIEC{topk[i]} "
            f"NRMSE={online_results['NRMSE']:.4f}, "
            f"NMAE={online_results['NMAE']:.4f} "
        )
        result_dicts[f"online-wiec{topk[i]}"] = online_results

    return result_dicts


def Execute(config):
    log("*" * 20 + "Experiment Start" + "*" * 20)
    metrics = collections.defaultdict(lambda: collections.defaultdict(list))
    for runId in range(config.rounds):
        results = ExecuteOnce(config, runId)
        for key, values in results.items():
            for metric, value in values.items():
                metrics[key][metric].append(value)
    log("*" * 20 + " Experiment Results: " + "*" * 20)
    for key in metrics:
        for metric in metrics[key]:
            mean_value = np.mean(metrics[key][metric])
            std_value = np.std(metrics[key][metric])
            log(f"{key:13s} - {metric:5s}: {mean_value:.4f} ± {std_value:.4f} ")
    log("*" * 20 + "Experiment Success" + "*" * 20)
    return True


if __name__ == "__main__":
    parser = argparse.ArgumentParser()

    # Debug Configuration
    parser.add_argument("--debug", type=bool, default=False)

    # Dataset Configuration
    parser.add_argument("--dataset", type=str, default="geant")
    parser.add_argument("--density", type=float, default=0.02)
    parser.add_argument("--rounds", type=int, default=1)
    parser.add_argument("--quantile", type=int, default=99)
    parser.add_argument("--print_freq", type=int, default=1)
    parser.add_argument(
        "--noise_ratio",
        type=float,
        required=True,
        help="Ratio of sampled training values selected for perturbation",
    )
    parser.add_argument(
        "--noise_amplitude",
        type=float,
        default=0.15,
        help="Maximum relative change of each selected training value",
    )

    # Error Compensation Configuration
    parser.add_argument("--topk", type=int, default=1)
    parser.add_argument("--lmda", type=float, default=0.73)

    # Learning Rate and Weight Decay Configuration
    parser.add_argument("--tc_lr", type=float, default=2e-3)
    parser.add_argument("--tc_wd", type=float, default=1e-5)
    parser.add_argument("--tf_lr", type=float, default=2e-3)
    parser.add_argument("--tf_wd", type=float, default=1e-5)
    parser.add_argument("--pt_lr", type=float, default=1e-3)
    parser.add_argument("--pt_wd", type=float, default=1e-5)
    parser.add_argument("--retrieved_method", type=str, default="softmax")

    # Tensor Completion Configuration
    parser.add_argument("--model", type=str, default="QuickFix-t")
    parser.add_argument("--num_users", type=int, default=23)
    parser.add_argument("--num_servs", type=int, default=23)
    parser.add_argument("--num_slots", type=int, default=10000)

    parser.add_argument("--num_times", type=int, default=200)
    parser.add_argument("--num_preds", type=int, default=75)
    parser.add_argument("--num_offsets", type=int, default=50)

    parser.add_argument("--window", type=int, default=12)
    parser.add_argument("--rank", type=int, default=30)

    parser.add_argument("--batchsize", type=int, default=128)
    parser.add_argument("--tc_epochs", type=int, default=50)
    parser.add_argument("--tf_epochs", type=int, default=50)
    parser.add_argument("--pt_epochs", type=int, default=50)
    parser.add_argument("--device", type=str, default="cuda")
    parser.add_argument("--patience", type=int, default=5)
    parser.add_argument("--extender", type=int, default=1)
    config = parser.parse_args()

    if not 0.0 <= config.noise_ratio <= 1.0:
        parser.error("--noise_ratio must be within [0, 1]")
    if not 0.0 <= config.noise_amplitude <= 1.0:
        parser.error("--noise_amplitude must be within [0, 1]")

    exper_detail = (
        f"Dataset : {config.dataset.upper()}, Model : {config.model}, "
        f"Density : {config.density}, Bs : {config.batchsize}, "
        f"Rank : {config.rank}, Training noise ratio : {config.noise_ratio}, "
        f"Training noise amplitude : {config.noise_amplitude}, "
    )
    noise_ratio_label = f"{config.noise_ratio:g}".replace(".", "p")
    noise_amplitude_label = f"{config.noise_amplitude:g}".replace(".", "p")
    log_filename = (
        f"Model_{config.model}_{config.dataset}_D{config.density:.3f}_"
        f"R{config.rank}_TrainNoiseRatio{noise_ratio_label}_"
        f"Amp{noise_amplitude_label}"
    )
    print(log_filename)
    log = Logger(log_filename, exper_detail, config)
    config.log = log

    log(str(config))
    set_seed(2023)
    Execute(config)
