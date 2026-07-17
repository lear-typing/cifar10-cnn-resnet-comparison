"""Run dataset-free structural and integration checks."""

from __future__ import annotations

import importlib
import json
import tempfile
from pathlib import Path

import numpy as np
import torch

from benchmark import benchmark_model
from evaluation import classification_metrics_from_confusion_matrix
from experiment_tracking import write_experiment_record
from generate_report import plot_confusion_matrix, plot_training_curves
from models import SimpleCNN, create_resnet18
from utils import resolve_checkpoint_path


EXPECTED_PARAMETERS = {
    "simplecnn": 620_810,
    "resnet18": 11_173_962,
}


def verify_model(name: str, model: torch.nn.Module) -> None:
    device = torch.device("cpu")
    model = model.to(device).eval()
    sample_batch = torch.randn(2, 3, 32, 32, device=device)
    with torch.inference_mode():
        output = model(sample_batch)

    parameter_count = sum(parameter.numel() for parameter in model.parameters())
    assert parameter_count == EXPECTED_PARAMETERS[name]
    assert output.shape == (2, 10)
    assert torch.isfinite(output).all()
    print(
        f"{name}: OK | parameters={parameter_count} | "
        f"output_shape={tuple(output.shape)}"
    )


def verify_checkpoint_resolution(temp_dir: Path) -> None:
    checkpoint_dir = temp_dir / "checkpoints"
    checkpoint_dir.mkdir()
    validation = checkpoint_dir / "best_resnet18_validation.pth"
    legacy = checkpoint_dir / "best_resnet18.pth"
    explicit = checkpoint_dir / "custom.pth"

    legacy.touch()
    assert resolve_checkpoint_path(
        "resnet18",
        checkpoint_dir=checkpoint_dir,
    ) == legacy

    validation.touch()
    assert resolve_checkpoint_path(
        "resnet18",
        checkpoint_dir=checkpoint_dir,
    ) == validation

    explicit.touch()
    assert resolve_checkpoint_path(
        "resnet18",
        requested_path=explicit,
        checkpoint_dir=checkpoint_dir,
    ) == explicit

    missing_dir = temp_dir / "missing"
    try:
        resolve_checkpoint_path("simplecnn", checkpoint_dir=missing_dir)
    except FileNotFoundError as exc:
        message = str(exc)
        assert str(
            (missing_dir / "best_simplecnn_validation.pth").resolve()
        ) in message
        assert str((missing_dir / "best_simplecnn.pth").resolve()) in message
    else:
        raise AssertionError("缺失 checkpoint 时未抛出异常")


def verify_experiment_record(temp_dir: Path) -> None:
    record = {
        "run_id": "verification_run",
        "model_name": "simplecnn",
        "epoch_history": [],
        "final_test_accuracy": 0.0,
    }
    output = write_experiment_record(record, temp_dir / "runs")
    with output.open("r", encoding="utf-8") as input_file:
        loaded = json.load(input_file)
    assert loaded == record
    assert not list(output.parent.glob("*.tmp"))


def verify_classification_metrics() -> dict[str, object]:
    matrix = np.eye(10, dtype=np.int64) * 5
    matrix[0, 1] = 1
    metrics = classification_metrics_from_confusion_matrix(
        matrix,
        tuple(str(index) for index in range(10)),
    )
    assert 0.0 <= float(metrics["macro_f1"]) <= 1.0
    assert len(metrics["per_class"]) == 10
    assert np.asarray(metrics["confusion_matrix"]).shape == (10, 10)
    return metrics


def verify_figure_generation(
    temp_dir: Path,
    metrics: dict[str, object],
) -> None:
    run_record = {
        "run_id": "verification_run",
        "model_name": "simplecnn",
        "epoch_history": [
            {
                "epoch": 1,
                "train_loss": 1.5,
                "validation_loss": 1.4,
                "validation_accuracy": 45.0,
            },
            {
                "epoch": 2,
                "train_loss": 1.2,
                "validation_loss": 1.1,
                "validation_accuracy": 55.0,
            },
        ],
    }
    evaluation_record = {
        "model_name": "simplecnn",
        "confusion_matrix": metrics["confusion_matrix"],
    }
    curve_path = temp_dir / "training.png"
    confusion_path = temp_dir / "confusion.png"
    plot_training_curves(run_record, curve_path)
    plot_confusion_matrix(evaluation_record, confusion_path)
    assert curve_path.stat().st_size > 0
    assert confusion_path.stat().st_size > 0


def verify_cpu_benchmark() -> None:
    result = benchmark_model(
        SimpleCNN(),
        torch.device("cpu"),
        batch_sizes=(1, 4),
        warmup_iterations=1,
        measurement_iterations=2,
    )
    assert result["peak_cuda_memory_mb"] is None
    assert float(result["batches"]["1"]["latency_ms"]) > 0
    assert float(
        result["batches"]["4"]["throughput_images_per_second"]
    ) > 0


def verify_imports() -> None:
    for module_name in (
        "config",
        "utils",
        "train",
        "test",
        "predict",
        "experiment_tracking",
        "evaluation",
        "benchmark",
        "generate_report",
    ):
        importlib.import_module(module_name)


def main() -> None:
    torch.manual_seed(42)
    verify_model("simplecnn", SimpleCNN())
    verify_model("resnet18", create_resnet18())
    verify_imports()

    with tempfile.TemporaryDirectory() as temporary_directory:
        temp_dir = Path(temporary_directory)
        verify_checkpoint_resolution(temp_dir)
        verify_experiment_record(temp_dir)
        metrics = verify_classification_metrics()
        verify_figure_generation(temp_dir, metrics)
        verify_cpu_benchmark()

    print(f"PyTorch: {torch.__version__}")
    print("Project verification: OK")


if __name__ == "__main__":
    main()
