"""Detailed CIFAR-10 evaluation with structured metrics and confusion matrix."""

from __future__ import annotations

import argparse
from datetime import datetime
from pathlib import Path
from typing import Any, Sequence

import numpy as np
import torch
from torch import nn

from config import (
    CHECKPOINT_DIR,
    CIFAR10_CLASSES,
    DATA_DIR,
    DEFAULT_BATCH_SIZE,
    DEFAULT_NUM_WORKERS,
    EVALUATIONS_DIR,
    PROJECT_ROOT,
    PROTOCOL_VERSION,
    RESULTS_DIR,
)
from experiment_tracking import (
    find_latest_run_record,
    get_git_commit,
    load_json_file,
    write_json_atomic,
)
from utils import (
    create_test_loader,
    get_device,
    load_model_from_checkpoint,
    resolve_checkpoint_path,
)


def classification_metrics_from_confusion_matrix(
    confusion_matrix: np.ndarray,
    class_names: Sequence[str],
) -> dict[str, Any]:
    """Compute aggregate and per-class metrics from a true-by-pred matrix."""
    matrix = np.asarray(confusion_matrix, dtype=np.int64)
    expected_shape = (len(class_names), len(class_names))
    if matrix.shape != expected_shape:
        raise ValueError(
            f"confusion matrix 形状必须为 {expected_shape}，实际为 {matrix.shape}"
        )
    if np.any(matrix < 0):
        raise ValueError("confusion matrix 不能包含负数")

    true_positive = np.diag(matrix).astype(np.float64)
    support = matrix.sum(axis=1).astype(np.float64)
    predicted = matrix.sum(axis=0).astype(np.float64)

    precision = np.divide(
        true_positive,
        predicted,
        out=np.zeros_like(true_positive),
        where=predicted > 0,
    )
    recall = np.divide(
        true_positive,
        support,
        out=np.zeros_like(true_positive),
        where=support > 0,
    )
    f1 = np.divide(
        2 * precision * recall,
        precision + recall,
        out=np.zeros_like(true_positive),
        where=(precision + recall) > 0,
    )

    total = int(matrix.sum())
    correct = int(true_positive.sum())
    if total == 0:
        raise ValueError("confusion matrix 没有样本")

    per_class = []
    for index, class_name in enumerate(class_names):
        per_class.append(
            {
                "class_name": class_name,
                "precision": float(precision[index]),
                "recall": float(recall[index]),
                "f1": float(f1[index]),
                "support": int(support[index]),
                "accuracy": float(recall[index] * 100.0),
            }
        )

    return {
        "test_accuracy": 100.0 * correct / total,
        "macro_precision": float(precision.mean()),
        "macro_recall": float(recall.mean()),
        "macro_f1": float(f1.mean()),
        "per_class": per_class,
        "confusion_matrix": matrix.tolist(),
    }


@torch.inference_mode()
def evaluate_classifier(
    model: nn.Module,
    data_loader: torch.utils.data.DataLoader,
    device: torch.device,
    class_names: Sequence[str] = CIFAR10_CLASSES,
) -> dict[str, Any]:
    """Evaluate loss and classification metrics on one complete data split."""
    model.eval()
    criterion = nn.CrossEntropyLoss()
    total_loss = 0.0
    total_samples = 0
    matrix = torch.zeros(
        (len(class_names), len(class_names)),
        dtype=torch.int64,
    )

    for images, labels in data_loader:
        images = images.to(device, non_blocking=device.type == "cuda")
        labels = labels.to(device, non_blocking=device.type == "cuda")
        outputs = model(images)
        batch_size = labels.size(0)
        total_loss += criterion(outputs, labels).item() * batch_size
        total_samples += batch_size

        predictions = outputs.argmax(dim=1)
        flat_indices = (
            labels.detach().cpu() * len(class_names)
            + predictions.detach().cpu()
        )
        matrix += torch.bincount(
            flat_indices,
            minlength=len(class_names) ** 2,
        ).reshape(len(class_names), len(class_names))

    if total_samples == 0:
        raise ValueError("测试数据集为空")

    metrics = classification_metrics_from_confusion_matrix(
        matrix.numpy(),
        class_names,
    )
    metrics["test_loss"] = total_loss / total_samples
    return metrics


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="生成正式 CIFAR-10 评估记录")
    parser.add_argument("--model", choices=["simplecnn", "resnet18"], required=True)
    parser.add_argument("--checkpoint", type=Path, default=None)
    parser.add_argument("--run-record", type=Path, default=None)
    parser.add_argument("--runs-dir", type=Path, default=RESULTS_DIR)
    parser.add_argument("--output-dir", type=Path, default=EVALUATIONS_DIR)
    parser.add_argument("--data-dir", type=Path, default=DATA_DIR)
    parser.add_argument("--batch-size", type=int, default=DEFAULT_BATCH_SIZE)
    parser.add_argument("--num-workers", type=int, default=DEFAULT_NUM_WORKERS)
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
    run_record_path = args.run_record or find_latest_run_record(
        args.model,
        args.runs_dir,
    )
    run_record = load_json_file(run_record_path)
    if run_record.get("model_name") != args.model:
        raise ValueError(
            f"运行记录模型为 {run_record.get('model_name')}，"
            f"不是 {args.model}"
        )

    checkpoint_path = resolve_checkpoint_path(
        args.model,
        args.checkpoint,
        CHECKPOINT_DIR,
    )
    device = get_device()
    model, checkpoint = load_model_from_checkpoint(
        checkpoint_path,
        device,
        expected_model_name=args.model,
    )
    checkpoint_run_id = checkpoint.get("run_id")
    if checkpoint_run_id and checkpoint_run_id != run_record.get("run_id"):
        raise ValueError(
            "checkpoint 与运行记录不匹配: "
            f"{checkpoint_run_id} != {run_record.get('run_id')}"
        )

    test_loader = create_test_loader(
        args.data_dir,
        args.batch_size,
        args.num_workers,
    )
    metrics = evaluate_classifier(model, test_loader, device)
    run_id = str(run_record["run_id"])
    evaluation_record = {
        "run_id": run_id,
        "evaluated_at": datetime.now().astimezone().isoformat(timespec="seconds"),
        "git_commit": get_git_commit(PROJECT_ROOT),
        "protocol_version": PROTOCOL_VERSION,
        "model_name": args.model,
        "checkpoint_path": _project_relative_path(checkpoint_path),
        "run_record_path": _project_relative_path(run_record_path),
        "device": str(device),
        "gpu_name": (
            torch.cuda.get_device_name(device)
            if device.type == "cuda"
            else None
        ),
        "classification_metric_scale": "precision_recall_f1_are_0_to_1",
        **metrics,
    }
    output_path = args.output_dir / f"{run_id}_evaluation.json"
    write_json_atomic(
        evaluation_record,
        output_path,
        overwrite=args.overwrite,
    )

    print(f"Test Loss: {float(metrics['test_loss']):.4f}")
    print(f"Test Accuracy: {float(metrics['test_accuracy']):.2f}%")
    print(f"Macro F1: {float(metrics['macro_f1']):.4f}")
    print(f"Evaluation record: {output_path}")


if __name__ == "__main__":
    main()
