"""Generate figures and a machine-readable comparison from real result JSON."""

from __future__ import annotations

import argparse
from pathlib import Path
from typing import Any, Mapping, Sequence

import matplotlib
import numpy as np

matplotlib.use("Agg")
import matplotlib.pyplot as plt

from config import (
    BENCHMARKS_DIR,
    CIFAR10_CLASSES,
    EVALUATIONS_DIR,
    FIGURES_DIR,
    RESULTS_DIR,
    SUMMARY_PATH,
)
from experiment_tracking import (
    find_latest_run_record,
    load_json_file,
    write_json_atomic,
)


MODEL_ORDER = ("simplecnn", "resnet18")
MODEL_LABELS = {
    "simplecnn": "SimpleCNN",
    "resnet18": "ResNet18",
}
MODEL_COLORS = {
    "simplecnn": "#2F6B9A",
    "resnet18": "#C45A3C",
}


def _prepare_output(path: Path) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)


def plot_training_curves(run_record: Mapping[str, Any], output_path: Path) -> None:
    """Plot train/validation loss and validation accuracy for one real run."""
    history = list(run_record.get("epoch_history", []))
    if not history:
        raise ValueError("运行记录缺少 epoch_history，无法生成训练曲线")

    epochs = [int(item["epoch"]) for item in history]
    train_loss = [float(item["train_loss"]) for item in history]
    validation_loss = [float(item["validation_loss"]) for item in history]
    validation_accuracy = [
        float(item["validation_accuracy"]) for item in history
    ]

    figure, axes = plt.subplots(1, 2, figsize=(11, 4.2))
    axes[0].plot(epochs, train_loss, marker="o", label="Train loss")
    axes[0].plot(
        epochs,
        validation_loss,
        marker="s",
        label="Validation loss",
    )
    axes[0].set_title(f"{MODEL_LABELS.get(str(run_record['model_name']), run_record['model_name'])} Loss")
    axes[0].set_xlabel("Epoch")
    axes[0].set_ylabel("Cross-entropy loss")
    axes[0].grid(alpha=0.25)
    axes[0].legend()

    axes[1].plot(
        epochs,
        validation_accuracy,
        marker="o",
        color=MODEL_COLORS.get(str(run_record["model_name"]), "#2F6B9A"),
    )
    axes[1].set_title("Validation Accuracy")
    axes[1].set_xlabel("Epoch")
    axes[1].set_ylabel("Accuracy (%)")
    axes[1].grid(alpha=0.25)

    figure.suptitle(f"Training Curves — {run_record['run_id']}", fontsize=11)
    figure.tight_layout()
    _prepare_output(output_path)
    figure.savefig(output_path, dpi=180, bbox_inches="tight")
    plt.close(figure)


def plot_confusion_matrix(
    evaluation_record: Mapping[str, Any],
    output_path: Path,
    class_names: Sequence[str] = CIFAR10_CLASSES,
) -> None:
    """Render a true-label by predicted-label confusion matrix."""
    matrix = np.asarray(evaluation_record.get("confusion_matrix"), dtype=np.int64)
    expected_shape = (len(class_names), len(class_names))
    if matrix.shape != expected_shape:
        raise ValueError(
            f"confusion matrix 形状必须为 {expected_shape}，实际为 {matrix.shape}"
        )

    figure, axis = plt.subplots(figsize=(8.5, 7.5))
    image = axis.imshow(matrix, interpolation="nearest", cmap="Blues")
    figure.colorbar(image, ax=axis, fraction=0.046, pad=0.04)
    axis.set(
        xticks=np.arange(len(class_names)),
        yticks=np.arange(len(class_names)),
        xticklabels=class_names,
        yticklabels=class_names,
        xlabel="Predicted label",
        ylabel="True label",
        title=(
            f"Confusion Matrix — "
            f"{MODEL_LABELS.get(str(evaluation_record['model_name']), evaluation_record['model_name'])}"
        ),
    )
    plt.setp(axis.get_xticklabels(), rotation=45, ha="right")

    threshold = matrix.max() / 2 if matrix.size else 0
    for row in range(matrix.shape[0]):
        for column in range(matrix.shape[1]):
            axis.text(
                column,
                row,
                str(matrix[row, column]),
                ha="center",
                va="center",
                fontsize=7,
                color="white" if matrix[row, column] > threshold else "black",
            )

    figure.tight_layout()
    _prepare_output(output_path)
    figure.savefig(output_path, dpi=180, bbox_inches="tight")
    plt.close(figure)


def plot_model_comparison(
    run_records: Mapping[str, Mapping[str, Any]],
    output_path: Path,
) -> None:
    """Compare accuracy, parameter count, training time, and peak memory."""
    labels = [MODEL_LABELS[name] for name in MODEL_ORDER]
    best_validation = [
        float(run_records[name]["best_validation_accuracy"])
        for name in MODEL_ORDER
    ]
    final_test = [
        float(run_records[name]["final_test_accuracy"])
        for name in MODEL_ORDER
    ]
    parameters_millions = [
        float(run_records[name]["parameter_count"]) / 1_000_000
        for name in MODEL_ORDER
    ]
    training_seconds = [
        float(run_records[name]["total_training_seconds"])
        for name in MODEL_ORDER
    ]
    peak_memory = [
        run_records[name].get("peak_cuda_memory_mb")
        for name in MODEL_ORDER
    ]

    figure, axes = plt.subplots(2, 2, figsize=(11, 8))
    positions = np.arange(len(labels))
    width = 0.34
    axes[0, 0].bar(
        positions - width / 2,
        best_validation,
        width,
        label="Best validation",
        color="#5B8DB8",
    )
    axes[0, 0].bar(
        positions + width / 2,
        final_test,
        width,
        label="Final test",
        color="#D16D4E",
    )
    axes[0, 0].set_xticks(positions, labels)
    axes[0, 0].set_ylabel("Accuracy (%)")
    axes[0, 0].set_title("Accuracy")
    axes[0, 0].legend()

    axes[0, 1].bar(labels, parameters_millions, color=["#2F6B9A", "#C45A3C"])
    axes[0, 1].set_ylabel("Parameters (millions)")
    axes[0, 1].set_title("Model Size")

    axes[1, 0].bar(labels, training_seconds, color=["#2F6B9A", "#C45A3C"])
    axes[1, 0].set_ylabel("Seconds")
    axes[1, 0].set_title("Total Training and Final Evaluation Time")

    if all(value is not None for value in peak_memory):
        axes[1, 1].bar(
            labels,
            [float(value) for value in peak_memory],
            color=["#2F6B9A", "#C45A3C"],
        )
        axes[1, 1].set_ylabel("Peak allocated memory (MiB)")
    else:
        axes[1, 1].text(
            0.5,
            0.5,
            "CUDA memory unavailable",
            ha="center",
            va="center",
            transform=axes[1, 1].transAxes,
        )
        axes[1, 1].set_xticks([])
        axes[1, 1].set_yticks([])
    axes[1, 1].set_title("Training CUDA Memory")

    for axis in axes.flat:
        axis.grid(axis="y", alpha=0.2)
    figure.suptitle("CIFAR-10 Model Comparison")
    figure.tight_layout()
    _prepare_output(output_path)
    figure.savefig(output_path, dpi=180, bbox_inches="tight")
    plt.close(figure)


def plot_per_class_accuracy(
    evaluation_records: Mapping[str, Mapping[str, Any]],
    output_path: Path,
) -> None:
    """Compare per-class recall/accuracy between the two models."""
    figure, axis = plt.subplots(figsize=(12, 5))
    positions = np.arange(len(CIFAR10_CLASSES))
    width = 0.38
    for index, model_name in enumerate(MODEL_ORDER):
        values = [
            float(item["accuracy"])
            for item in evaluation_records[model_name]["per_class"]
        ]
        offset = (index - 0.5) * width
        axis.bar(
            positions + offset,
            values,
            width,
            label=MODEL_LABELS[model_name],
            color=MODEL_COLORS[model_name],
        )

    axis.set_xticks(positions, CIFAR10_CLASSES, rotation=35, ha="right")
    axis.set_ylabel("Per-class accuracy (%)")
    axis.set_title("Per-class Test Accuracy")
    axis.grid(axis="y", alpha=0.25)
    axis.legend()
    figure.tight_layout()
    _prepare_output(output_path)
    figure.savefig(output_path, dpi=180, bbox_inches="tight")
    plt.close(figure)


def _most_confused_pair(
    evaluation_record: Mapping[str, Any],
) -> dict[str, Any]:
    matrix = np.asarray(evaluation_record["confusion_matrix"], dtype=np.int64)
    off_diagonal = matrix.copy()
    np.fill_diagonal(off_diagonal, -1)
    flat_index = int(off_diagonal.argmax())
    true_index, predicted_index = np.unravel_index(flat_index, matrix.shape)
    return {
        "true_class": CIFAR10_CLASSES[true_index],
        "predicted_class": CIFAR10_CLASSES[predicted_index],
        "count": int(matrix[true_index, predicted_index]),
    }


def build_summary(
    run_records: Mapping[str, Mapping[str, Any]],
    evaluation_records: Mapping[str, Mapping[str, Any]],
    benchmark_record: Mapping[str, Any],
) -> dict[str, Any]:
    """Build the final cross-model summary from formal source records."""
    models: dict[str, Any] = {}
    for model_name in MODEL_ORDER:
        run = run_records[model_name]
        evaluation = evaluation_records[model_name]
        benchmark = benchmark_record["models"][model_name]
        models[model_name] = {
            "run_id": run["run_id"],
            "parameters": run["parameter_count"],
            "best_epoch": run["best_epoch"],
            "best_validation_accuracy": run["best_validation_accuracy"],
            "final_test_accuracy": evaluation["test_accuracy"],
            "macro_f1": evaluation["macro_f1"],
            "training_seconds": run["total_training_seconds"],
            "peak_cuda_memory_mb": run["peak_cuda_memory_mb"],
            "batch1_latency_ms": benchmark["batch1_latency_ms"],
            "batch128_throughput_images_per_second": benchmark[
                "batch128_throughput_images_per_second"
            ],
            "most_confused_pair": _most_confused_pair(evaluation),
        }

    simple = models["simplecnn"]
    resnet = models["resnet18"]
    accuracy_gain = (
        float(resnet["final_test_accuracy"])
        - float(simple["final_test_accuracy"])
    )
    parameter_increase = int(resnet["parameters"]) - int(simple["parameters"])
    comparison = {
        "resnet18_accuracy_gain_percentage_points": accuracy_gain,
        "parameter_ratio": (
            float(resnet["parameters"]) / float(simple["parameters"])
        ),
        "training_time_ratio": (
            float(resnet["training_seconds"])
            / float(simple["training_seconds"])
        ),
        "batch1_latency_ratio": (
            float(resnet["batch1_latency_ms"])
            / float(simple["batch1_latency_ms"])
        ),
        "additional_parameters_per_accuracy_point": (
            parameter_increase / accuracy_gain
            if abs(accuracy_gain) > 1e-12
            else None
        ),
    }
    return {
        "source": {
            "simplecnn_run_id": simple["run_id"],
            "resnet18_run_id": resnet["run_id"],
            "benchmark_generated_at": benchmark_record["generated_at"],
        },
        "models": models,
        "comparison": comparison,
    }


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="生成正式实验图表与汇总")
    parser.add_argument("--simplecnn-run", type=Path, default=None)
    parser.add_argument("--resnet18-run", type=Path, default=None)
    parser.add_argument("--runs-dir", type=Path, default=RESULTS_DIR)
    parser.add_argument("--simplecnn-evaluation", type=Path, default=None)
    parser.add_argument("--resnet18-evaluation", type=Path, default=None)
    parser.add_argument("--evaluations-dir", type=Path, default=EVALUATIONS_DIR)
    parser.add_argument(
        "--benchmark",
        type=Path,
        default=BENCHMARKS_DIR / "model_benchmark.json",
    )
    parser.add_argument("--figures-dir", type=Path, default=FIGURES_DIR)
    parser.add_argument("--summary", type=Path, default=SUMMARY_PATH)
    parser.add_argument("--overwrite", action="store_true")
    return parser.parse_args()


def _validate_records(
    run_records: Mapping[str, Mapping[str, Any]],
    evaluations: Mapping[str, Mapping[str, Any]],
    benchmark: Mapping[str, Any],
) -> None:
    for model_name in MODEL_ORDER:
        run = run_records[model_name]
        evaluation = evaluations[model_name]
        if run.get("model_name") != model_name:
            raise ValueError(f"运行记录模型不匹配: {model_name}")
        if evaluation.get("model_name") != model_name:
            raise ValueError(f"评估记录模型不匹配: {model_name}")
        if run.get("run_id") != evaluation.get("run_id"):
            raise ValueError(f"运行记录和评估记录 run_id 不匹配: {model_name}")
        if model_name not in benchmark.get("models", {}):
            raise ValueError(f"benchmark 缺少模型: {model_name}")
        benchmark_run_id = benchmark["models"][model_name].get("run_id")
        if benchmark_run_id and benchmark_run_id != run.get("run_id"):
            raise ValueError(f"benchmark 与运行记录不匹配: {model_name}")
        if abs(
            float(run["final_test_accuracy"])
            - float(evaluation["test_accuracy"])
        ) > 1e-9:
            raise ValueError(f"训练和正式评估的测试准确率不一致: {model_name}")


def main() -> None:
    args = parse_args()
    run_paths = {
        "simplecnn": args.simplecnn_run
        or find_latest_run_record("simplecnn", args.runs_dir),
        "resnet18": args.resnet18_run
        or find_latest_run_record("resnet18", args.runs_dir),
    }
    run_records = {
        name: load_json_file(path) for name, path in run_paths.items()
    }

    evaluation_paths = {
        "simplecnn": args.simplecnn_evaluation
        or args.evaluations_dir
        / f"{run_records['simplecnn']['run_id']}_evaluation.json",
        "resnet18": args.resnet18_evaluation
        or args.evaluations_dir
        / f"{run_records['resnet18']['run_id']}_evaluation.json",
    }
    evaluations = {
        name: load_json_file(path)
        for name, path in evaluation_paths.items()
    }
    benchmark = load_json_file(args.benchmark)
    _validate_records(run_records, evaluations, benchmark)

    figure_paths = {
        "simplecnn_training": args.figures_dir
        / "simplecnn_training_curves.png",
        "resnet18_training": args.figures_dir
        / "resnet18_training_curves.png",
        "comparison": args.figures_dir
        / "model_accuracy_comparison.png",
        "simplecnn_confusion": args.figures_dir
        / "confusion_matrix_simplecnn.png",
        "resnet18_confusion": args.figures_dir
        / "confusion_matrix_resnet18.png",
        "per_class": args.figures_dir
        / "per_class_accuracy_comparison.png",
    }
    if not args.overwrite:
        existing = [path for path in figure_paths.values() if path.exists()]
        if args.summary.exists():
            existing.append(args.summary)
        if existing:
            raise FileExistsError(
                "报告产物已存在；使用 --overwrite 明确重新生成: "
                + ", ".join(str(path) for path in existing)
            )

    plot_training_curves(
        run_records["simplecnn"],
        figure_paths["simplecnn_training"],
    )
    plot_training_curves(
        run_records["resnet18"],
        figure_paths["resnet18_training"],
    )
    plot_model_comparison(run_records, figure_paths["comparison"])
    plot_confusion_matrix(
        evaluations["simplecnn"],
        figure_paths["simplecnn_confusion"],
    )
    plot_confusion_matrix(
        evaluations["resnet18"],
        figure_paths["resnet18_confusion"],
    )
    plot_per_class_accuracy(evaluations, figure_paths["per_class"])

    summary = build_summary(run_records, evaluations, benchmark)
    write_json_atomic(summary, args.summary, overwrite=args.overwrite)
    print(f"Summary: {args.summary}")
    for path in figure_paths.values():
        print(f"Figure: {path}")


if __name__ == "__main__":
    main()
