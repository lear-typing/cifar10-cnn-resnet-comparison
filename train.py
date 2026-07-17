"""Train CIFAR-10 models with validation selection and traceable run records."""

from __future__ import annotations

import argparse
import time
from datetime import datetime
from pathlib import Path
from typing import Any

import torch
from torch import nn

from config import (
    CHECKPOINT_DIR,
    DATA_DIR,
    DEFAULT_BATCH_SIZE,
    DEFAULT_EPOCHS,
    DEFAULT_LEARNING_RATE,
    DEFAULT_NUM_WORKERS,
    DEFAULT_SEED,
    DEFAULT_VALIDATION_SIZE,
    DEFAULT_WEIGHT_DECAY,
    PROJECT_ROOT,
    PROTOCOL_VERSION,
    RESULTS_DIR,
)
from experiment_tracking import (
    build_run_id,
    collect_environment_metadata,
    get_git_commit,
    sanitize_run_name,
    write_experiment_record,
)
from utils import (
    create_model,
    create_test_loader,
    create_train_val_loaders,
    evaluate_loss_and_accuracy,
    get_device,
    load_model_from_checkpoint,
    save_checkpoint,
    set_seed,
)


OPTIMIZER_NAMES = ("adam", "sgd")
SCHEDULER_NAMES = ("none", "cosine", "step")


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="训练 CIFAR-10 分类模型")
    parser.add_argument("--model", choices=["simplecnn", "resnet18"], required=True)
    parser.add_argument("--epochs", type=int, default=DEFAULT_EPOCHS)
    parser.add_argument("--batch-size", type=int, default=DEFAULT_BATCH_SIZE)
    parser.add_argument("--lr", type=float, default=DEFAULT_LEARNING_RATE)
    parser.add_argument(
        "--weight-decay",
        type=float,
        default=DEFAULT_WEIGHT_DECAY,
    )
    parser.add_argument("--optimizer", choices=OPTIMIZER_NAMES, default="adam")
    parser.add_argument("--scheduler", choices=SCHEDULER_NAMES, default="none")
    parser.add_argument("--data-dir", type=Path, default=DATA_DIR)
    parser.add_argument("--checkpoints-dir", type=Path, default=CHECKPOINT_DIR)
    parser.add_argument("--results-dir", type=Path, default=RESULTS_DIR)
    parser.add_argument("--run-name", type=str, default=None)
    parser.add_argument("--num-workers", type=int, default=DEFAULT_NUM_WORKERS)
    parser.add_argument("--seed", type=int, default=DEFAULT_SEED)
    parser.add_argument(
        "--validation-size",
        type=int,
        default=DEFAULT_VALIDATION_SIZE,
        help="从 50000 张官方训练图片中固定划出的验证集大小",
    )
    return parser.parse_args()


def create_optimizer(
    model: nn.Module,
    optimizer_name: str,
    learning_rate: float,
    weight_decay: float,
) -> torch.optim.Optimizer:
    if optimizer_name == "adam":
        return torch.optim.Adam(
            model.parameters(),
            lr=learning_rate,
            weight_decay=weight_decay,
        )
    if optimizer_name == "sgd":
        return torch.optim.SGD(
            model.parameters(),
            lr=learning_rate,
            momentum=0.9,
            weight_decay=weight_decay,
        )
    raise ValueError(f"不支持的 optimizer: {optimizer_name}")


def create_scheduler(
    optimizer: torch.optim.Optimizer,
    scheduler_name: str,
    epochs: int,
) -> torch.optim.lr_scheduler.LRScheduler | None:
    if scheduler_name == "none":
        return None
    if scheduler_name == "cosine":
        return torch.optim.lr_scheduler.CosineAnnealingLR(
            optimizer,
            T_max=epochs,
        )
    if scheduler_name == "step":
        return torch.optim.lr_scheduler.StepLR(
            optimizer,
            step_size=max(1, epochs // 3),
            gamma=0.1,
        )
    raise ValueError(f"不支持的 scheduler: {scheduler_name}")


def train_one_epoch(
    model: nn.Module,
    train_loader: torch.utils.data.DataLoader,
    criterion: nn.Module,
    optimizer: torch.optim.Optimizer,
    device: torch.device,
) -> float:
    """Complete one epoch and return the sample-weighted average loss."""
    model.train()
    total_loss = 0.0
    total_samples = 0

    for images, labels in train_loader:
        images = images.to(device, non_blocking=device.type == "cuda")
        labels = labels.to(device, non_blocking=device.type == "cuda")

        optimizer.zero_grad()
        outputs = model(images)
        loss = criterion(outputs, labels)
        loss.backward()
        optimizer.step()

        current_batch_size = labels.size(0)
        total_loss += loss.item() * current_batch_size
        total_samples += current_batch_size

    if total_samples == 0:
        raise ValueError("训练数据集为空")
    return total_loss / total_samples


def _project_relative_path(path: Path) -> str:
    resolved_path = path.resolve()
    try:
        return resolved_path.relative_to(PROJECT_ROOT.resolve()).as_posix()
    except ValueError:
        return str(resolved_path)


def _print_run_configuration(
    args: argparse.Namespace,
    run_id: str,
    device: torch.device,
    parameter_count: int,
    git_commit: str,
) -> None:
    print("实验配置:")
    print(
        f"  run_id={run_id} | model={args.model} | "
        f"parameters={parameter_count}"
    )
    print(
        f"  epochs={args.epochs} | batch_size={args.batch_size} | "
        f"seed={args.seed} | validation_size={args.validation_size}"
    )
    print(
        f"  optimizer={args.optimizer} | scheduler={args.scheduler} | "
        f"lr={args.lr} | weight_decay={args.weight_decay}"
    )
    print(
        f"  device={device} | protocol={PROTOCOL_VERSION} | "
        f"git_commit={git_commit}"
    )


def main() -> None:
    args = parse_args()
    if args.epochs < 1:
        raise ValueError("--epochs 必须大于 0")
    if args.batch_size < 1:
        raise ValueError("--batch-size 必须大于 0")
    if args.lr <= 0:
        raise ValueError("--lr 必须大于 0")
    if args.weight_decay < 0:
        raise ValueError("--weight-decay 不能小于 0")

    started_at = datetime.now().astimezone()
    run_started = time.perf_counter()
    set_seed(args.seed)
    device = get_device()
    git_commit = get_git_commit(PROJECT_ROOT)
    run_id = build_run_id(
        started_at,
        args.model,
        args.seed,
        args.results_dir,
        args.run_name,
    )

    model = create_model(args.model).to(device)
    parameter_count = sum(parameter.numel() for parameter in model.parameters())
    environment = collect_environment_metadata(device)
    _print_run_configuration(
        args,
        run_id,
        device,
        parameter_count,
        git_commit,
    )
    if device.type == "cuda":
        print(f"  gpu={environment['gpu_name']} | cuda={environment['cuda_runtime']}")

    train_loader, validation_loader = create_train_val_loaders(
        args.data_dir,
        args.batch_size,
        args.num_workers,
        args.validation_size,
        args.seed,
    )
    criterion = nn.CrossEntropyLoss()
    optimizer = create_optimizer(
        model,
        args.optimizer,
        args.lr,
        args.weight_decay,
    )
    scheduler = create_scheduler(optimizer, args.scheduler, args.epochs)

    checkpoint_path = (
        args.checkpoints_dir / f"best_{args.model}_validation.pth"
    )
    checkpoint_metadata: dict[str, Any] = {
        "run_id": run_id,
        "started_at": started_at.isoformat(timespec="seconds"),
        "seed": args.seed,
        "epochs": args.epochs,
        "batch_size": args.batch_size,
        "learning_rate": args.lr,
        "weight_decay": args.weight_decay,
        "optimizer": args.optimizer,
        "scheduler": args.scheduler,
        "validation_size": args.validation_size,
        "parameter_count": parameter_count,
        "git_commit": git_commit,
        "protocol_version": PROTOCOL_VERSION,
    }

    best_validation_accuracy = float("-inf")
    best_epoch = 0
    epoch_history: list[dict[str, float | int]] = []

    if device.type == "cuda":
        torch.cuda.reset_peak_memory_stats(device)

    for epoch in range(1, args.epochs + 1):
        epoch_started = time.perf_counter()
        learning_rate = float(optimizer.param_groups[0]["lr"])
        train_loss = train_one_epoch(
            model,
            train_loader,
            criterion,
            optimizer,
            device,
        )
        validation_loss, validation_accuracy = evaluate_loss_and_accuracy(
            model,
            validation_loader,
            device,
            criterion,
        )
        epoch_seconds = time.perf_counter() - epoch_started
        epoch_history.append(
            {
                "epoch": epoch,
                "train_loss": train_loss,
                "validation_loss": validation_loss,
                "validation_accuracy": validation_accuracy,
                "epoch_seconds": epoch_seconds,
                "learning_rate": learning_rate,
            }
        )

        print(
            f"Epoch [{epoch:02d}/{args.epochs:02d}] "
            f"Train Loss: {train_loss:.4f} | "
            f"Validation Loss: {validation_loss:.4f} | "
            f"Validation Accuracy: {validation_accuracy:.2f}% | "
            f"Time: {epoch_seconds:.1f}s"
        )

        if validation_accuracy > best_validation_accuracy:
            best_validation_accuracy = validation_accuracy
            best_epoch = epoch
            save_checkpoint(
                checkpoint_path,
                model,
                args.model,
                epoch,
                validation_accuracy,
                validation_loss,
                train_loss,
                checkpoint_metadata,
            )
            print(f"  保存新的最佳验证模型: {checkpoint_path}")

        if scheduler is not None:
            scheduler.step()

    best_model, _ = load_model_from_checkpoint(
        checkpoint_path,
        device,
        expected_model_name=args.model,
    )
    test_loader = create_test_loader(
        args.data_dir,
        args.batch_size,
        args.num_workers,
    )
    final_test_loss, final_test_accuracy = evaluate_loss_and_accuracy(
        best_model,
        test_loader,
        device,
        criterion,
    )

    finished_at = datetime.now().astimezone()
    total_training_seconds = time.perf_counter() - run_started
    average_epoch_seconds = sum(
        float(item["epoch_seconds"]) for item in epoch_history
    ) / len(epoch_history)
    peak_cuda_memory_mb = (
        torch.cuda.max_memory_allocated(device) / (1024**2)
        if device.type == "cuda"
        else None
    )

    run_record: dict[str, Any] = {
        "run_id": run_id,
        "run_name": sanitize_run_name(args.run_name),
        "started_at": started_at.isoformat(timespec="seconds"),
        "finished_at": finished_at.isoformat(timespec="seconds"),
        "git_commit": git_commit,
        "protocol_version": PROTOCOL_VERSION,
        "model_name": args.model,
        "parameter_count": parameter_count,
        "seed": args.seed,
        "epochs": args.epochs,
        "batch_size": args.batch_size,
        "learning_rate": args.lr,
        "weight_decay": args.weight_decay,
        "optimizer": args.optimizer,
        "scheduler": args.scheduler,
        "validation_size": args.validation_size,
        **environment,
        "epoch_history": epoch_history,
        "best_epoch": best_epoch,
        "best_validation_accuracy": best_validation_accuracy,
        "final_test_loss": final_test_loss,
        "final_test_accuracy": final_test_accuracy,
        "total_training_seconds": total_training_seconds,
        "average_epoch_seconds": average_epoch_seconds,
        "peak_cuda_memory_mb": peak_cuda_memory_mb,
        "checkpoint_path": _project_relative_path(checkpoint_path),
    }
    result_path = write_experiment_record(run_record, args.results_dir)

    print(f"Best Validation Accuracy: {best_validation_accuracy:.2f}%")
    print(f"Final Test Accuracy: {final_test_accuracy:.2f}%")
    print(f"Checkpoint: {checkpoint_path}")
    print(f"Run record: {result_path}")


if __name__ == "__main__":
    main()
