import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import argparse
import hashlib
import json
import os
import random
import time
import uuid
from datetime import datetime, timezone

import numpy as np
import torch

from modules.online.quickfix.tensor.quick_fix import QuickFix
from modules.online.quickfix.cuda_inference import online_memory_size


def parse_args():
    parser = argparse.ArgumentParser(
        description="Run a fixed synthetic QuickFix background-training workload."
    )
    parser.add_argument("--run-dir", type=Path, default=Path("results/async_speed/training"))
    parser.add_argument("--parallel", action="store_true")
    parser.add_argument("--barrier-timeout", type=float, default=300.0)
    parser.add_argument("--device", type=str, default="cuda:0")

    parser.add_argument("--dataset", type=str, default="abilene")
    parser.add_argument("--num-users", type=int, default=12)
    parser.add_argument("--num-servs", type=int, default=12)
    parser.add_argument("--num-times", type=int, default=400)
    parser.add_argument("--num-preds", type=int, default=60)
    parser.add_argument("--num-offsets", type=int, default=45)
    parser.add_argument("--window", type=int, default=12)
    parser.add_argument("--rank", type=int, default=20)
    parser.add_argument("--density", type=float, default=0.02)
    parser.add_argument("--topk", type=int, default=6)
    parser.add_argument("--lmda", type=float, default=0.8)
    parser.add_argument("--lsh-bits", type=int, default=64)
    parser.add_argument("--memory-size", type=int, default=None)
    parser.add_argument("--memory-seed", type=int, default=2027)

    parser.add_argument("--batch-size", type=int, default=128)
    parser.add_argument("--epochs", type=int, default=50)
    parser.add_argument("--steps-per-epoch", type=int, default=20)
    parser.add_argument("--warmup-steps", type=int, default=20)
    parser.add_argument("--learning-rate", type=float, default=1e-3)
    parser.add_argument("--weight-decay", type=float, default=1e-5)
    parser.add_argument("--align-weight", type=float, default=1e-3)
    parser.add_argument("--max-grad-norm", type=float, default=1.0)
    parser.add_argument("--model-seed", type=int, default=2023)
    parser.add_argument("--training-seed", type=int, default=2024)
    parser.add_argument("--data-seed", type=int, default=2025)
    return parser.parse_args()


def atomic_json_dump(value, path):
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary_path = path.with_name(f".{path.name}.{os.getpid()}.tmp")
    with temporary_path.open("w", encoding="utf-8") as file:
        json.dump(value, file, indent=2, sort_keys=True)
        file.write("\n")
        file.flush()
        os.fsync(file.fileno())
    os.replace(temporary_path, path)


def atomic_torch_save(value, path):
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary_path = path.with_name(f".{path.name}.{os.getpid()}.tmp")
    torch.save(value, temporary_path)
    os.replace(temporary_path, path)


def read_json(path):
    with path.open("r", encoding="utf-8") as file:
        return json.load(file)


def wait_for_session_marker(path, session_id, timeout):
    deadline = time.monotonic() + timeout
    while time.monotonic() < deadline:
        if path.exists():
            marker = read_json(path)
            if marker["session_id"] == session_id:
                return marker
        time.sleep(0.05)
    raise TimeoutError(f"Timed out waiting for {path}")


def set_reproducible_seed(seed):
    os.environ.setdefault("CUBLAS_WORKSPACE_CONFIG", ":4096:8")
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)
    torch.use_deterministic_algorithms(True)


def synchronize(device):
    if device.type == "cuda":
        torch.cuda.synchronize(device)


def state_dict_to_cpu(model):
    return {
        name: tensor.detach().cpu().clone()
        for name, tensor in model.state_dict().items()
    }


def state_dict_sha256(state_dict):
    digest = hashlib.sha256()
    for name, tensor in sorted(state_dict.items()):
        cpu_tensor = tensor.detach().cpu().contiguous()
        digest.update(name.encode("utf-8"))
        digest.update(str(cpu_tensor.dtype).encode("ascii"))
        digest.update(str(tuple(cpu_tensor.shape)).encode("ascii"))
        digest.update(cpu_tensor.numpy().tobytes())
    return digest.hexdigest()


def canonical_sha256(value):
    payload = json.dumps(value, sort_keys=True, separators=(",", ":")).encode("utf-8")
    return hashlib.sha256(payload).hexdigest()


def latency_summary(latencies_ms):
    values = np.asarray(latencies_ms, dtype=np.float64)
    return {
        "count": int(values.size),
        "mean": float(values.mean()),
        "p50": float(np.percentile(values, 50)),
        "p95": float(np.percentile(values, 95)),
        "p99": float(np.percentile(values, 99)),
        "min": float(values.min()),
        "max": float(values.max()),
    }


def utc_now():
    return datetime.now(timezone.utc).isoformat()


def device_record(device):
    record = {
        "requested": str(device),
        "type": device.type,
        "cuda_mps_active_thread_percentage": (
            int(os.environ["CUDA_MPS_ACTIVE_THREAD_PERCENTAGE"])
            if "CUDA_MPS_ACTIVE_THREAD_PERCENTAGE" in os.environ
            else None
        ),
        "cpu_affinity": sorted(os.sched_getaffinity(0)),
        "torch_num_threads": torch.get_num_threads(),
        "torch_num_interop_threads": torch.get_num_interop_threads(),
    }
    if device.type == "cuda":
        properties = torch.cuda.get_device_properties(device)
        record.update(
            {
                "name": properties.name,
                "total_memory_bytes": properties.total_memory,
                "multi_processor_count": properties.multi_processor_count,
                "cuda_version": torch.version.cuda,
            }
        )
    return record


def make_model_config(args):
    memory_size = args.memory_size
    if memory_size is None:
        memory_size = online_memory_size(
            args.density,
            args.num_preds,
            args.num_users,
            args.num_servs,
            args.batch_size,
        )
    return {
        "dataset": args.dataset,
        "num_users": args.num_users,
        "num_servs": args.num_servs,
        "num_times": args.num_times,
        "num_preds": args.num_preds,
        "num_offsets": args.num_offsets,
        "window": args.window,
        "rank": args.rank,
        "device": args.device,
        "extender": 1,
        "density": args.density,
        "topk": args.topk,
        "lmda": args.lmda,
        "lsh_bits": args.lsh_bits,
        "memory_size": memory_size,
        "memory_seed": args.memory_seed,
        "retrieved_method": "mean",
    }


def make_training_config(args):
    total_steps = args.epochs * args.steps_per_epoch
    return {
        "trained_component": "light_tc.extender",
        "batch_size": args.batch_size,
        "epochs": args.epochs,
        "steps_per_epoch": args.steps_per_epoch,
        "total_steps": total_steps,
        "warmup_steps": args.warmup_steps,
        "optimizer": "Adam",
        "learning_rate": args.learning_rate,
        "weight_decay": args.weight_decay,
        "align_weight": args.align_weight,
        "max_grad_norm": args.max_grad_norm,
        "model_seed": args.model_seed,
        "training_seed": args.training_seed,
        "data_seed": args.data_seed,
        "precision": "float32",
        "synthetic_workload": True,
        "measurement_scope": (
            "forward, backward, optimizer step, and device synchronization; "
            "epoch parameter hashing excluded"
        ),
    }


def make_synthetic_workload(args):
    generator = torch.Generator(device="cpu")
    generator.manual_seed(args.data_seed)
    shape = (args.epochs, args.steps_per_epoch, args.batch_size)
    return {
        "time": torch.randint(args.num_preds, shape, generator=generator),
        "user": torch.randint(args.num_users, shape, generator=generator),
        "service": torch.randint(args.num_servs, shape, generator=generator),
        "target": torch.rand(shape, generator=generator),
    }


def reset_training_rng(seed):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


def prepare_trainable_parameters(model):
    for parameter in model.parameters():
        parameter.requires_grad_(False)
    for parameter in model.light_tc.extender.parameters():
        parameter.requires_grad_(True)
    return list(model.light_tc.extender.parameters())


def make_optimizer(parameters, args):
    return torch.optim.Adam(
        parameters,
        lr=args.learning_rate,
        weight_decay=args.weight_decay,
    )


def train_step(model, optimizer, batch, args, device):
    optimizer.zero_grad(set_to_none=False)
    time_idx = batch["time"].to(device)
    user_idx = batch["user"].to(device)
    service_idx = batch["service"].to(device)
    target = batch["target"].to(device)
    output = model.light_tc.predict_forward(time_idx, user_idx, service_idx)
    prediction_loss = torch.nn.functional.mse_loss(
        output["preds"].reshape_as(target), target
    )
    loss = prediction_loss + args.align_weight * output["align_loss"]
    loss.backward()
    torch.nn.utils.clip_grad_norm_(
        model.light_tc.extender.parameters(), args.max_grad_norm
    )
    optimizer.step()
    return loss


def main():
    args = parse_args()
    args.run_dir.mkdir(parents=True, exist_ok=True)
    device = torch.device(args.device)
    torch.set_float32_matmul_precision("highest")
    set_reproducible_seed(args.model_seed)

    model_config = make_model_config(args)
    model = QuickFix(argparse.Namespace(**model_config))
    model.train()
    trainable_parameters = prepare_trainable_parameters(model)
    initial_state = state_dict_to_cpu(model)
    initial_parameter_hash = state_dict_sha256(initial_state)
    training_config = make_training_config(args)
    workload_identity = {
        "model_config": {**model_config, "device": device.type},
        "training_config": training_config,
        "initial_parameter_sha256": initial_parameter_hash,
    }
    workload_id = canonical_sha256(workload_identity)
    session_id = uuid.uuid4().hex

    initial_checkpoint_path = args.run_dir / "initial_model.pt"
    final_checkpoint_path = args.run_dir / "final_model.pt"
    training_ready_path = args.run_dir / "training.ready.json"
    inference_ready_path = args.run_dir / "inference.ready.json"
    start_path = args.run_dir / "start.json"
    inference_started_path = args.run_dir / "inference.started.json"
    training_done_path = args.run_dir / "training.done.json"
    result_path = args.run_dir / "training.json"

    initial_checkpoint = {
        "format_version": 1,
        "session_id": session_id,
        "workload_id": workload_id,
        "model_config": model_config,
        "training_config": training_config,
        "initial_parameter_sha256": initial_parameter_hash,
        "model_state": initial_state,
    }
    atomic_torch_save(initial_checkpoint, initial_checkpoint_path)

    workload = make_synthetic_workload(args)
    optimizer = make_optimizer(trainable_parameters, args)
    reset_training_rng(args.training_seed)
    for warmup_step in range(args.warmup_steps):
        epoch_index = (warmup_step // args.steps_per_epoch) % args.epochs
        step_index = warmup_step % args.steps_per_epoch
        batch = {
            name: values[epoch_index, step_index]
            for name, values in workload.items()
        }
        train_step(model, optimizer, batch, args, device)
    synchronize(device)

    model.load_state_dict(initial_state)
    trainable_parameters = prepare_trainable_parameters(model)
    optimizer = make_optimizer(trainable_parameters, args)
    reset_training_rng(args.training_seed)

    if args.parallel:
        atomic_json_dump(
            {
                "role": "background_training",
                "session_id": session_id,
                "workload_id": workload_id,
                "ready_at": utc_now(),
            },
            training_ready_path,
        )
        inference_ready = wait_for_session_marker(
            inference_ready_path, session_id, args.barrier_timeout
        )
        assert inference_ready["workload_id"] == workload_id
        atomic_json_dump(
            {
                "session_id": session_id,
                "workload_id": workload_id,
                "started_at": utc_now(),
                "started_unix_ns": time.time_ns(),
            },
            start_path,
        )
        inference_started = wait_for_session_marker(
            inference_started_path, session_id, args.barrier_timeout
        )
        assert inference_started["workload_id"] == workload_id

    synchronize(device)
    started_at = utc_now()
    started_unix_ns = time.time_ns()
    wall_start = time.perf_counter()
    step_latencies_ms = []
    epoch_records = []
    loss = None
    for epoch_index in range(args.epochs):
        synchronize(device)
        epoch_start = time.perf_counter()
        epoch_step_latencies_ms = []
        for step_index in range(args.steps_per_epoch):
            batch = {
                name: values[epoch_index, step_index]
                for name, values in workload.items()
            }
            step_start = time.perf_counter()
            loss = train_step(model, optimizer, batch, args, device)
            synchronize(device)
            step_latency_ms = (time.perf_counter() - step_start) * 1000.0
            epoch_step_latencies_ms.append(step_latency_ms)
            step_latencies_ms.append(step_latency_ms)
        synchronize(device)
        epoch_seconds = time.perf_counter() - epoch_start
        epoch_parameter_hash = state_dict_sha256(model.state_dict())
        epoch_record = {
            "epoch": epoch_index + 1,
            "completed_steps": args.steps_per_epoch,
            "wall_seconds": epoch_seconds,
            "steps_per_second": args.steps_per_epoch / epoch_seconds,
            "samples_per_second": (
                args.steps_per_epoch * args.batch_size / epoch_seconds
            ),
            "step_latency_ms": latency_summary(epoch_step_latencies_ms),
            "parameter_sha256": epoch_parameter_hash,
            "final_loss": float(loss.detach().cpu()),
        }
        epoch_records.append(epoch_record)
        print(
            f"epoch {epoch_index + 1:03d}/{args.epochs:03d} | "
            f"steps={args.steps_per_epoch} | "
            f"steps/s={epoch_record['steps_per_second']:.2f} | "
            f"p95={epoch_record['step_latency_ms']['p95']:.3f} ms"
        )
    synchronize(device)
    wall_seconds = time.perf_counter() - wall_start
    training_seconds = sum(record["wall_seconds"] for record in epoch_records)
    total_steps = args.epochs * args.steps_per_epoch
    finished_unix_ns = time.time_ns()
    finished_at = utc_now()

    final_state = state_dict_to_cpu(model)
    final_parameter_hash = state_dict_sha256(final_state)
    final_checkpoint = {
        "format_version": 1,
        "session_id": session_id,
        "workload_id": workload_id,
        "model_config": model_config,
        "training_config": training_config,
        "initial_parameter_sha256": initial_parameter_hash,
        "final_parameter_sha256": final_parameter_hash,
        "model_state": final_state,
    }
    atomic_torch_save(final_checkpoint, final_checkpoint_path)

    result = {
        "status": "completed",
        "role": "background_training",
        "mode": "parallel" if args.parallel else "serial",
        "session_id": session_id,
        "workload_id": workload_id,
        "device": device_record(device),
        "model_config": model_config,
        "training_config": training_config,
        "parameter_count": sum(parameter.numel() for parameter in model.parameters()),
        "trainable_parameter_count": sum(
            parameter.numel() for parameter in model.light_tc.extender.parameters()
        ),
        "initial_parameter_sha256": initial_parameter_hash,
        "final_parameter_sha256": final_parameter_hash,
        "initial_checkpoint": str(initial_checkpoint_path),
        "final_checkpoint": str(final_checkpoint_path),
        "started_at": started_at,
        "finished_at": finished_at,
        "started_unix_ns": started_unix_ns,
        "finished_unix_ns": finished_unix_ns,
        "wall_seconds": wall_seconds,
        "training_seconds": training_seconds,
        "completed_epochs": len(epoch_records),
        "completed_steps": total_steps,
        "steps_per_second": total_steps / training_seconds,
        "samples_per_second": total_steps * args.batch_size / training_seconds,
        "step_latency_ms": latency_summary(step_latencies_ms),
        "epoch_records": epoch_records,
        "final_loss": float(loss.detach().cpu()),
    }
    atomic_json_dump(result, result_path)
    atomic_json_dump(
        {
            "session_id": session_id,
            "workload_id": workload_id,
            "finished_at": finished_at,
            "finished_unix_ns": finished_unix_ns,
            "completed_epochs": len(epoch_records),
            "completed_steps": total_steps,
            "result": str(result_path),
            "final_checkpoint": str(final_checkpoint_path),
        },
        training_done_path,
    )

    print(
        f"background training completed | mode={result['mode']} | "
        f"epochs={result['completed_epochs']}/{args.epochs} | "
        f"steps/s={result['steps_per_second']:.2f} | "
        f"p95={result['step_latency_ms']['p95']:.3f} ms | "
        f"workload_id={workload_id[:12]} | result={result_path}"
    )


if __name__ == "__main__":
    main()
