"""Measure model inference latency, throughput, size, and CUDA memory."""

from __future__ import annotations

import argparse
import time
from datetime import datetime
from pathlib import Path
from typing import Any, Sequence

import torch
from torch import nn

from config import (
    BENCHMARKS_DIR,
    CHECKPOINT_DIR,
    PROJECT_ROOT,
    PROTOCOL_VERSION,
)
from experiment_tracking import get_git_commit, write_json_atomic
from utils import (
    get_device,
    load_model_from_checkpoint,
    resolve_checkpoint_path,
)


def _synchronize(device: torch.device) -> None:
    if device.type == "cuda":
        torch.cuda.synchronize(device)


@torch.inference_mode()
def measure_batch_latency(
    model: nn.Module,
    device: torch.device,
    batch_size: int,
    warmup_iterations: int,
    measurement_iterations: int,
) -> dict[str, float]:
    """Measure average end-to-end forward latency for one batch size."""
    inputs = torch.randn(batch_size, 3, 32, 32, device=device)
    for _ in range(warmup_iterations):
        outputs = model(inputs)
    _synchronize(device)

    elapsed_seconds = 0.0
    for _ in range(measurement_iterations):
        _synchronize(device)
        started = time.perf_counter()
        outputs = model(inputs)
        _synchronize(device)
        elapsed_seconds += time.perf_counter() - started

    if not torch.isfinite(outputs).all():
        raise RuntimeError("benchmark 输出包含 NaN 或 Inf")

    average_seconds = elapsed_seconds / measurement_iterations
    return {
        "latency_ms": average_seconds * 1000.0,
        "throughput_images_per_second": batch_size / average_seconds,
    }


def benchmark_model(
    model: nn.Module,
    device: torch.device,
    *,
    batch_sizes: Sequence[int] = (1, 128),
    warmup_iterations: int = 20,
    measurement_iterations: int = 100,
) -> dict[str, Any]:
    """Benchmark one already-loaded model on CPU or CUDA."""
    if warmup_iterations < 0 or measurement_iterations < 1:
        raise ValueError("benchmark 迭代次数无效")
    if any(batch_size < 1 for batch_size in batch_sizes):
        raise ValueError("batch size 必须大于 0")

    model = model.to(device).eval()
    if device.type == "cuda":
        torch.cuda.reset_peak_memory_stats(device)

    batch_results: dict[str, dict[str, float]] = {}
    for batch_size in batch_sizes:
        batch_results[str(batch_size)] = measure_batch_latency(
            model,
            device,
            batch_size,
            warmup_iterations,
            measurement_iterations,
        )

    peak_cuda_memory_mb = (
        torch.cuda.max_memory_allocated(device) / (1024**2)
        if device.type == "cuda"
        else None
    )
    return {
        "batches": batch_results,
        "peak_cuda_memory_mb": peak_cuda_memory_mb,
    }


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="评测两个 CIFAR-10 模型的推理效率")
    parser.add_argument(
        "--models",
        nargs="+",
        choices=["simplecnn", "resnet18"],
        default=["simplecnn", "resnet18"],
    )
    parser.add_argument("--checkpoint-dir", type=Path, default=CHECKPOINT_DIR)
    parser.add_argument(
        "--output",
        type=Path,
        default=BENCHMARKS_DIR / "model_benchmark.json",
    )
    parser.add_argument("--warmup-iterations", type=int, default=20)
    parser.add_argument("--measurement-iterations", type=int, default=100)
    parser.add_argument("--overwrite", action="store_true")
    return parser.parse_args()


def _project_relative_path(path: Path) -> str:
    resolved_path = path.resolve()
    try:
        return resolved_path.relative_to(PROJECT_ROOT.resolve()).as_posix()
    except ValueError:
        return str(resolved_path)


def main() -> None:
    args = parse_args()
    device = get_device()
    model_results: dict[str, Any] = {}

    for model_name in args.models:
        checkpoint_path = resolve_checkpoint_path(
            model_name,
            checkpoint_dir=args.checkpoint_dir,
        )
        model, checkpoint = load_model_from_checkpoint(
            checkpoint_path,
            device,
            expected_model_name=model_name,
        )
        parameter_count = sum(
            parameter.numel() for parameter in model.parameters()
        )
        measurements = benchmark_model(
            model,
            device,
            batch_sizes=(1, 128),
            warmup_iterations=args.warmup_iterations,
            measurement_iterations=args.measurement_iterations,
        )
        model_results[model_name] = {
            "run_id": checkpoint.get("run_id"),
            "checkpoint_path": _project_relative_path(checkpoint_path),
            "checkpoint_size_mb": checkpoint_path.stat().st_size / (1024**2),
            "parameter_count": parameter_count,
            "batch1_latency_ms": measurements["batches"]["1"]["latency_ms"],
            "batch128_latency_ms": measurements["batches"]["128"]["latency_ms"],
            "batch128_throughput_images_per_second": measurements["batches"][
                "128"
            ]["throughput_images_per_second"],
            "peak_cuda_memory_mb": measurements["peak_cuda_memory_mb"],
        }
        print(
            f"{model_name}: batch1="
            f"{model_results[model_name]['batch1_latency_ms']:.3f}ms | "
            f"batch128 throughput="
            f"{model_results[model_name]['batch128_throughput_images_per_second']:.1f} img/s"
        )

        del model
        if device.type == "cuda":
            torch.cuda.empty_cache()

    record = {
        "generated_at": datetime.now().astimezone().isoformat(timespec="seconds"),
        "git_commit": get_git_commit(PROJECT_ROOT),
        "protocol_version": PROTOCOL_VERSION,
        "device": str(device),
        "gpu_name": (
            torch.cuda.get_device_name(device)
            if device.type == "cuda"
            else None
        ),
        "warmup_iterations": args.warmup_iterations,
        "measurement_iterations": args.measurement_iterations,
        "models": model_results,
    }
    write_json_atomic(record, args.output, overwrite=args.overwrite)
    print(f"Benchmark record: {args.output}")


if __name__ == "__main__":
    main()
