"""Train SimpleCNN or CIFAR-10-adapted ResNet18 with validation selection."""

import argparse
from pathlib import Path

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
)
from utils import (
    create_model,
    create_test_loader,
    create_train_val_loaders,
    evaluate,
    get_device,
    load_model_from_checkpoint,
    save_checkpoint,
    set_seed,
)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="训练 CIFAR-10 分类模型")
    parser.add_argument("--model", choices=["simplecnn", "resnet18"], required=True)
    parser.add_argument("--epochs", type=int, default=DEFAULT_EPOCHS)
    parser.add_argument("--batch-size", type=int, default=DEFAULT_BATCH_SIZE)
    parser.add_argument("--lr", type=float, default=DEFAULT_LEARNING_RATE)
    parser.add_argument("--data-dir", type=Path, default=DATA_DIR)
    parser.add_argument("--checkpoints-dir", type=Path, default=CHECKPOINT_DIR)
    parser.add_argument("--num-workers", type=int, default=DEFAULT_NUM_WORKERS)
    parser.add_argument("--seed", type=int, default=DEFAULT_SEED)
    parser.add_argument(
        "--validation-size",
        type=int,
        default=DEFAULT_VALIDATION_SIZE,
        help="从 50000 张官方训练图片中固定划出的验证集大小",
    )
    return parser.parse_args()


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

    return total_loss / total_samples


def main() -> None:
    args = parse_args()
    if args.epochs < 1:
        raise ValueError("--epochs 必须大于 0")

    set_seed(args.seed)
    device = get_device()
    print(f"使用设备: {device}")
    if device.type == "cuda":
        print(f"CUDA 运行时: {torch.version.cuda}")
        print(f"GPU: {torch.cuda.get_device_name(0)}")

    train_loader, validation_loader = create_train_val_loaders(
        args.data_dir,
        args.batch_size,
        args.num_workers,
        args.validation_size,
        args.seed,
    )
    model = create_model(args.model).to(device)
    criterion = nn.CrossEntropyLoss()
    optimizer = torch.optim.Adam(model.parameters(), lr=args.lr)

    checkpoint_path = (
        args.checkpoints_dir / f"best_{args.model}_validation.pth"
    )
    best_validation_accuracy = 0.0

    for epoch in range(1, args.epochs + 1):
        train_loss = train_one_epoch(
            model, train_loader, criterion, optimizer, device
        )
        validation_accuracy = evaluate(model, validation_loader, device)
        print(
            f"Epoch [{epoch:02d}/{args.epochs:02d}] "
            f"Train Loss: {train_loss:.4f} | "
            f"Validation Accuracy: {validation_accuracy:.2f}%"
        )

        if validation_accuracy > best_validation_accuracy:
            best_validation_accuracy = validation_accuracy
            save_checkpoint(
                checkpoint_path,
                model,
                args.model,
                epoch,
                validation_accuracy,
                train_loss,
            )
            print(f"  保存新的最佳验证模型: {checkpoint_path}")

    best_model, _ = load_model_from_checkpoint(
        checkpoint_path, device, expected_model_name=args.model
    )
    test_loader = create_test_loader(
        args.data_dir, args.batch_size, args.num_workers
    )
    test_accuracy = evaluate(best_model, test_loader, device)

    print(f"Best Validation Accuracy: {best_validation_accuracy:.2f}%")
    print(f"Final Test Accuracy: {test_accuracy:.2f}%")


if __name__ == "__main__":
    main()
