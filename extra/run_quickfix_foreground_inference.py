import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import argparse
import hashlib
import json
import os
import time
from datetime import datetime, timezone

import faiss
import numpy as np
import torch

from modules.online.quickfix.tensor.quick_fix import QuickFix
from modules.online.quickfix.cuda_inference import (
    FaissQuickFixInference,
    RETRIEVAL_CORRECTION_CONTRACT,
    make_fixed_query_batch,
)


def parse_args():
    parser = argparse.ArgumentParser(
        description="Run continuous QuickFix foreground inference on synthetic requests."
    )
    parser.add_argument("--run-dir", type=Path, default=Path("results/async_speed/training"))
    parser.add_argument("--checkpoint", type=Path, default=None)
    parser.add_argument("--parallel", action="store_true")
    parser.add_argument("--barrier-timeout", type=float, default=300.0)
    parser.add_argument("--device", type=str, default="cuda:0")
    parser.add_argument("--batch-size", type=int, default=128)
    parser.add_argument("--repeats", type=int, default=2000)
    parser.add_argument("--warmup-steps", type=int, default=2000)
    parser.add_argument("--input-seed", type=int, default=2026)
    parser.add_argument("--marker-check-interval", type=int, default=100)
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


def read_json(path):
    with path.open("r", encoding="utf-8") as file:
        return json.load(file)


def wait_for_path(path, timeout):
    deadline = time.monotonic() + timeout
    while time.monotonic() < deadline:
        if path.exists():
            return path
        time.sleep(0.05)
    raise TimeoutError(f"Timed out waiting for {path}")


def wait_for_session_marker(path, session_id, timeout):
    deadline = time.monotonic() + timeout
    while time.monotonic() < deadline:
        if path.exists():
            marker = read_json(path)
            if marker["session_id"] == session_id:
                return marker
        time.sleep(0.05)
    raise TimeoutError(f"Timed out waiting for {path}")


def matching_session_marker(path, session_id):
    if not path.exists():
        return None
    marker = read_json(path)
    if marker["session_id"] == session_id:
        return marker
    return None


def synchronize(device):
    if device.type == "cuda":
        torch.cuda.synchronize(device)


def state_dict_sha256(state_dict):
    digest = hashlib.sha256()
    for name, tensor in sorted(state_dict.items()):
        cpu_tensor = tensor.detach().cpu().contiguous()
        digest.update(name.encode("utf-8"))
        digest.update(str(cpu_tensor.dtype).encode("ascii"))
        digest.update(str(tuple(cpu_tensor.shape)).encode("ascii"))
        digest.update(cpu_tensor.numpy().tobytes())
    return digest.hexdigest()


def latency_summary(latencies_ms):
    values = np.asarray(latencies_ms, dtype=np.float64)
    if values.size == 0:
        return {"count": 0}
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
        "faiss_omp_threads": faiss.omp_get_max_threads(),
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


def make_synthetic_input(model_config, batch_size, input_seed, device):
    return make_fixed_query_batch(
        batch_size,
        model_config["num_users"],
        model_config["num_servs"],
        model_config["num_preds"],
        input_seed,
        device,
    )


def main():
    args = parse_args()
    args.run_dir.mkdir(parents=True, exist_ok=True)
    device = torch.device(args.device)
    torch.set_float32_matmul_precision("highest")
    checkpoint_path = args.checkpoint or args.run_dir / "initial_model.pt"
    if args.parallel:
        wait_for_path(checkpoint_path, args.barrier_timeout)

    checkpoint = torch.load(checkpoint_path, map_location="cpu", weights_only=True)
    session_id = checkpoint["session_id"]
    workload_id = checkpoint["workload_id"]
    model_config = checkpoint["model_config"]
    training_config = checkpoint["training_config"]
    model_config["device"] = args.device

    model = QuickFix(argparse.Namespace(**model_config))
    model.load_state_dict(checkpoint["model_state"])
    model.eval()
    loaded_parameter_hash = state_dict_sha256(model.state_dict())
    assert loaded_parameter_hash == checkpoint["initial_parameter_sha256"]

    query_time, query_user, query_service = make_synthetic_input(
        model_config, args.batch_size, args.input_seed, device
    )
    cache_start = time.perf_counter()
    model.light_tc.setup_cache(select="predict")
    synchronize(device)
    cache_build_seconds = time.perf_counter() - cache_start

    memory_generator = torch.Generator(device=device)
    memory_generator.manual_seed(model_config["memory_seed"])
    memory_start = time.perf_counter()
    inference = FaissQuickFixInference(
        predictor=model.light_tc,
        error_memory=model.online_error_memory,
        query_time=query_time,
        query_user=query_user,
        query_service=query_service,
        memory_size=model_config["memory_size"],
        topk=model_config["topk"],
        generator=memory_generator,
    )
    synchronize(device)
    memory_build_seconds = time.perf_counter() - memory_start

    with torch.inference_mode():
        for _ in range(args.warmup_steps):
            inference.prepare()
            synchronize(device)
            output = inference()
        synchronize(device)

    inference_ready_path = args.run_dir / "inference.ready.json"
    start_path = args.run_dir / "start.json"
    inference_started_path = args.run_dir / "inference.started.json"
    training_done_path = args.run_dir / "training.done.json"
    result_path = args.run_dir / "inference.json"
    final_checkpoint_path = args.run_dir / "final_model.pt"

    if args.parallel:
        atomic_json_dump(
            {
                "role": "foreground_inference",
                "session_id": session_id,
                "workload_id": workload_id,
                "ready_at": utc_now(),
            },
            inference_ready_path,
        )
        start_marker = wait_for_session_marker(
            start_path, session_id, args.barrier_timeout
        )
        assert start_marker["workload_id"] == workload_id

    synchronize(device)
    started_at = utc_now()
    started_unix_ns = time.time_ns()
    wall_start = time.perf_counter()
    if args.parallel:
        atomic_json_dump(
            {
                "role": "foreground_inference",
                "session_id": session_id,
                "workload_id": workload_id,
                "started_at": started_at,
                "started_unix_ns": started_unix_ns,
            },
            inference_started_path,
        )
    concurrent_latencies_ms = []
    post_training_latencies_ms = []
    solo_latencies_ms = []
    training_done = None
    output = None

    with torch.inference_mode():
        for iteration in range(args.repeats):
            if args.parallel and iteration % args.marker_check_interval == 0:
                training_done = matching_session_marker(
                    training_done_path,
                    session_id,
                )
            inference.prepare()
            synchronize(device)
            iteration_start = time.perf_counter()
            output = inference()
            synchronize(device)
            latency_ms = (time.perf_counter() - iteration_start) * 1000.0
            if not args.parallel:
                solo_latencies_ms.append(latency_ms)
            elif training_done is None:
                concurrent_latencies_ms.append(latency_ms)
            else:
                post_training_latencies_ms.append(latency_ms)

    synchronize(device)
    wall_seconds = time.perf_counter() - wall_start
    finished_unix_ns = time.time_ns()
    finished_at = utc_now()

    final_checkpoint_verified = False
    final_parameter_hash = None
    if args.parallel:
        training_done = wait_for_session_marker(
            training_done_path, session_id, args.barrier_timeout
        )
        final_checkpoint = torch.load(
            final_checkpoint_path, map_location="cpu", weights_only=True
        )
        assert final_checkpoint["session_id"] == session_id
        assert final_checkpoint["workload_id"] == workload_id
        assert final_checkpoint["training_config"] == training_config
        assert training_done["completed_epochs"] == training_config["epochs"]
        assert training_done["completed_steps"] == training_config["total_steps"]
        final_parameter_hash = state_dict_sha256(final_checkpoint["model_state"])
        assert final_parameter_hash == final_checkpoint["final_parameter_sha256"]
        final_checkpoint_verified = True

    all_latencies_ms = (
        solo_latencies_ms + concurrent_latencies_ms + post_training_latencies_ms
    )
    batch_latency = latency_summary(all_latencies_ms)
    result = {
        "status": "completed",
        "role": "foreground_inference",
        "mode": "parallel" if args.parallel else "serial",
        "session_id": session_id,
        "workload_id": workload_id,
        "device": device_record(device),
        "training_schedule": {
            "epochs": training_config["epochs"],
            "steps_per_epoch": training_config["steps_per_epoch"],
            "total_steps": training_config["total_steps"],
        },
        "inference_config": {
            "benchmark_contract": RETRIEVAL_CORRECTION_CONTRACT,
            "dataset": model_config["dataset"],
            "batch_size": args.batch_size,
            "warmup_steps": args.warmup_steps,
            "measured_repetitions": args.repeats,
            "input_seed": args.input_seed,
            "query_time_index": int(query_time[0].item()),
            "unique_coordinate_count": int(
                torch.unique(
                    query_user * model_config["num_servs"] + query_service
                ).numel()
            ),
            "precision": "float32",
            "density": model_config["density"],
            "topk": model_config["topk"],
            "lambda": model_config["lmda"],
            "memory_size": model_config["memory_size"],
            "memory_seed": model_config["memory_seed"],
            "lsh_bits": model_config["lsh_bits"],
            "retrieval": (
                "CPU FAISS IndexBinaryHNSW search over IndexLSH codes"
            ),
            "aggregation": "vectorized NumPy mean",
            "timed_scope": "retrieval_to_corrected_output",
            "measurement_scope": (
                "FAISS query encoding and top-k retrieval, distance-threshold "
                "selection, vectorized NumPy Mean aggregation, CPU-to-CUDA "
                "transfer, and final error correction"
            ),
            "excluded_scope": (
                "predictor, hidden CUDA-to-CPU transfer, cache construction, "
                "memory append, and FAISS index training/insertion"
            ),
            "synthetic_workload": True,
        },
        "checkpoint": str(checkpoint_path),
        "loaded_parameter_sha256": loaded_parameter_hash,
        "initial_parameter_sha256": checkpoint["initial_parameter_sha256"],
        "initial_parameter_hash_match": True,
        "final_checkpoint_verified": final_checkpoint_verified,
        "final_parameter_sha256": final_parameter_hash,
        "cache_build_seconds": cache_build_seconds,
        "memory_build_seconds": memory_build_seconds,
        "started_at": started_at,
        "finished_at": finished_at,
        "started_unix_ns": started_unix_ns,
        "finished_unix_ns": finished_unix_ns,
        "wall_seconds": wall_seconds,
        "iterations": args.repeats,
        "samples_per_second": args.batch_size * 1000.0 / batch_latency["mean"],
        "batch_latency_ms": batch_latency,
        "concurrent_batch_latency_ms": latency_summary(concurrent_latencies_ms),
        "post_training_batch_latency_ms": latency_summary(post_training_latencies_ms),
        "solo_batch_latency_ms": latency_summary(solo_latencies_ms),
        "prediction_checksum": float(output.sum().detach().cpu()),
    }
    atomic_json_dump(result, result_path)
    print(
        f"foreground inference completed | mode={result['mode']} | "
        f"samples/s={result['samples_per_second']:.2f} | "
        f"mean={result['batch_latency_ms']['mean']:.3f} ms | "
        f"median={result['batch_latency_ms']['p50']:.3f} ms | "
        f"workload_id={workload_id[:12]} | result={result_path}"
    )


if __name__ == "__main__":
    main()
