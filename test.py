"""Load the best available checkpoint and evaluate the CIFAR-10 test split."""

import argparse
from pathlib import Path

from config import CHECKPOINT_DIR, DATA_DIR, DEFAULT_BATCH_SIZE, DEFAULT_NUM_WORKERS
from utils import (
    create_test_loader,
    evaluate,
    get_device,
    load_model_from_checkpoint,
    resolve_checkpoint_path,
)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="测试 CIFAR-10 分类模型")
    parser.add_argument("--model", choices=["simplecnn", "resnet18"], required=True)
    parser.add_argument(
        "--checkpoint",
        type=Path,
        default=None,
        help="默认优先使用 best_<model>_validation.pth，否则回退旧 checkpoint",
    )
    parser.add_argument("--data-dir", type=Path, default=DATA_DIR)
    parser.add_argument("--batch-size", type=int, default=DEFAULT_BATCH_SIZE)
    parser.add_argument("--num-workers", type=int, default=DEFAULT_NUM_WORKERS)
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    device = get_device()
    checkpoint_path = resolve_checkpoint_path(
        args.model,
        args.checkpoint,
        CHECKPOINT_DIR,
    )

    print(f"使用设备: {device}")
    model, checkpoint = load_model_from_checkpoint(
        checkpoint_path, device, expected_model_name=args.model
    )
    test_loader = create_test_loader(
        args.data_dir, args.batch_size, args.num_workers
    )
    accuracy = evaluate(model, test_loader, device)

    selection_metric = checkpoint.get("selection_metric", "legacy_test_accuracy")
    print(f"Checkpoint: {checkpoint_path}")
    print(f"保存于 epoch: {checkpoint.get('epoch', 'unknown')}")
    print(f"选择指标: {selection_metric}")
    if "validation_accuracy" in checkpoint:
        print(
            f"记录的 Validation Accuracy: "
            f"{float(checkpoint['validation_accuracy']):.2f}%"
        )
    print(f"Test Accuracy: {accuracy:.2f}%")


if __name__ == "__main__":
    main()
