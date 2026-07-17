"""Data loading, device selection, evaluation, and checkpoint utilities."""

from __future__ import annotations

import random
from pathlib import Path
from typing import Any, Mapping

import numpy as np
import torch
from torch import nn
from torch.utils.data import DataLoader, Subset
from torchvision import datasets, transforms

from config import CHECKPOINT_DIR, CIFAR10_MEAN, CIFAR10_STD
from models import SimpleCNN, create_resnet18


def set_seed(seed: int) -> None:
    """Seed Python, NumPy, and PyTorch for reproducible experiments."""
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


def get_device() -> torch.device:
    """Prefer CUDA on the Windows training machine and otherwise use CPU."""
    if torch.cuda.is_available():
        return torch.device("cuda")
    return torch.device("cpu")


def create_model(model_name: str, num_classes: int = 10) -> nn.Module:
    """Create one of the models exposed by the command-line interface."""
    name = model_name.lower()
    if name == "simplecnn":
        return SimpleCNN(num_classes=num_classes)
    if name == "resnet18":
        return create_resnet18(num_classes=num_classes)
    raise ValueError(f"不支持的模型: {model_name}")


def get_transforms() -> tuple[transforms.Compose, transforms.Compose]:
    """Return stochastic training and deterministic evaluation transforms."""
    normalize = transforms.Normalize(CIFAR10_MEAN, CIFAR10_STD)
    train_transform = transforms.Compose(
        [
            transforms.RandomCrop(32, padding=4),
            transforms.RandomHorizontalFlip(),
            transforms.ToTensor(),
            normalize,
        ]
    )
    eval_transform = transforms.Compose([transforms.ToTensor(), normalize])
    return train_transform, eval_transform


def _loader_options(batch_size: int, num_workers: int) -> dict[str, Any]:
    return {
        "batch_size": batch_size,
        "num_workers": num_workers,
        "pin_memory": torch.cuda.is_available(),
        # Windows worker processes are recreated for each pass so that
        # train/validation/test loaders always shut down cleanly.
        "persistent_workers": False,
    }


def create_train_val_loaders(
    data_dir: str | Path,
    batch_size: int,
    num_workers: int = 0,
    validation_size: int = 5000,
    seed: int = 42,
) -> tuple[DataLoader, DataLoader]:
    """Create a deterministic train/validation split from CIFAR-10 train data."""
    train_transform, eval_transform = get_transforms()
    try:
        augmented_dataset = datasets.CIFAR10(
            root=data_dir,
            train=True,
            download=False,
            transform=train_transform,
        )
        evaluation_dataset = datasets.CIFAR10(
            root=data_dir,
            train=True,
            download=False,
            transform=eval_transform,
        )
    except RuntimeError as exc:
        raise RuntimeError(
            f"在 {Path(data_dir).resolve()} 中未找到完整的 CIFAR-10 数据集。"
        ) from exc

    if not 0 < validation_size < len(augmented_dataset):
        raise ValueError(
            f"validation_size 必须在 1 到 {len(augmented_dataset) - 1} 之间"
        )

    generator = torch.Generator().manual_seed(seed)
    indices = torch.randperm(len(augmented_dataset), generator=generator).tolist()
    validation_indices = indices[:validation_size]
    training_indices = indices[validation_size:]

    training_dataset = Subset(augmented_dataset, training_indices)
    validation_dataset = Subset(evaluation_dataset, validation_indices)
    train_loader = DataLoader(
        training_dataset,
        shuffle=True,
        **_loader_options(batch_size, num_workers),
    )
    validation_loader = DataLoader(
        validation_dataset,
        shuffle=False,
        **_loader_options(batch_size, num_workers),
    )
    return train_loader, validation_loader


def create_test_loader(
    data_dir: str | Path,
    batch_size: int,
    num_workers: int = 0,
) -> DataLoader:
    """Create a loader for the untouched official CIFAR-10 test split."""
    _, eval_transform = get_transforms()
    try:
        test_dataset = datasets.CIFAR10(
            root=data_dir,
            train=False,
            download=False,
            transform=eval_transform,
        )
    except RuntimeError as exc:
        raise RuntimeError(
            f"在 {Path(data_dir).resolve()} 中未找到完整的 CIFAR-10 数据集。"
        ) from exc

    return DataLoader(
        test_dataset,
        shuffle=False,
        **_loader_options(batch_size, num_workers),
    )


@torch.inference_mode()
def evaluate_loss_and_accuracy(
    model: nn.Module,
    data_loader: DataLoader,
    device: torch.device,
    loss_fn: nn.Module,
) -> tuple[float, float]:
    """Return sample-weighted loss and classification accuracy percentage."""
    model.eval()
    total_loss = 0.0
    correct = 0
    total = 0
    for images, labels in data_loader:
        images = images.to(device, non_blocking=device.type == "cuda")
        labels = labels.to(device, non_blocking=device.type == "cuda")
        outputs = model(images)
        batch_size = labels.size(0)
        total_loss += loss_fn(outputs, labels).item() * batch_size
        predictions = outputs.argmax(dim=1)
        correct += (predictions == labels).sum().item()
        total += batch_size

    if total == 0:
        raise ValueError("评估数据集为空")
    return total_loss / total, 100.0 * correct / total


@torch.inference_mode()
def evaluate(
    model: nn.Module, data_loader: DataLoader, device: torch.device
) -> float:
    """Return classification accuracy as a percentage."""
    _, accuracy = evaluate_loss_and_accuracy(
        model,
        data_loader,
        device,
        nn.CrossEntropyLoss(),
    )
    return accuracy


def resolve_checkpoint_path(
    model_name: str,
    requested_path: Path | None = None,
    checkpoint_dir: Path = CHECKPOINT_DIR,
) -> Path:
    """Resolve an explicit, validation-selected, or legacy checkpoint path."""
    if requested_path is not None:
        explicit_path = Path(requested_path)
        if explicit_path.is_file():
            return explicit_path
        raise FileNotFoundError(
            f"找不到显式指定的 checkpoint: {explicit_path.resolve()}"
        )

    checkpoint_dir = Path(checkpoint_dir)
    validation_checkpoint = (
        checkpoint_dir / f"best_{model_name}_validation.pth"
    )
    legacy_checkpoint = checkpoint_dir / f"best_{model_name}.pth"

    if validation_checkpoint.is_file():
        return validation_checkpoint
    if legacy_checkpoint.is_file():
        return legacy_checkpoint

    raise FileNotFoundError(
        "未找到可用的 checkpoint。完整候选路径:\n"
        f"- validation: {validation_checkpoint.resolve()}\n"
        f"- legacy: {legacy_checkpoint.resolve()}"
    )


def save_checkpoint(
    path: str | Path,
    model: nn.Module,
    model_name: str,
    epoch: int,
    validation_accuracy: float,
    validation_loss: float,
    train_loss: float,
    metadata: Mapping[str, Any],
) -> None:
    """Save the best validation-selected checkpoint for one training run."""
    required_metadata = {
        "seed",
        "epochs",
        "batch_size",
        "learning_rate",
        "weight_decay",
        "optimizer",
        "scheduler",
        "validation_size",
        "parameter_count",
        "git_commit",
        "protocol_version",
    }
    missing_metadata = sorted(required_metadata.difference(metadata))
    if missing_metadata:
        raise ValueError(
            "checkpoint metadata 缺少字段: "
            + ", ".join(missing_metadata)
        )

    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    checkpoint = dict(metadata)
    checkpoint.update(
        {
            "model_name": model_name,
            "model_state_dict": model.state_dict(),
            "epoch": epoch,
            "accuracy": validation_accuracy,
            "validation_accuracy": validation_accuracy,
            "validation_loss": validation_loss,
            "train_loss": train_loss,
            "selection_metric": "validation_accuracy",
        }
    )
    torch.save(checkpoint, path)


def load_checkpoint(path: str | Path, device: torch.device) -> dict[str, Any]:
    """Safely load a checkpoint produced by this project."""
    path = Path(path)
    if not path.is_file():
        raise FileNotFoundError(f"找不到 checkpoint: {path.resolve()}")
    try:
        return torch.load(path, map_location=device, weights_only=True)
    except TypeError:
        return torch.load(path, map_location=device)


def load_model_from_checkpoint(
    checkpoint_path: str | Path,
    device: torch.device,
    expected_model_name: str | None = None,
) -> tuple[nn.Module, dict[str, Any]]:
    """Recreate a model from checkpoint metadata and restore its weights."""
    checkpoint = load_checkpoint(checkpoint_path, device)
    model_name = checkpoint.get("model_name")
    if model_name not in {"simplecnn", "resnet18"}:
        raise ValueError("checkpoint 中缺少有效的 model_name。")
    if expected_model_name and model_name != expected_model_name:
        raise ValueError(
            f"checkpoint 模型是 {model_name}，不是 {expected_model_name}。"
        )

    model = create_model(model_name).to(device)
    model.load_state_dict(checkpoint["model_state_dict"])
    return model, checkpoint
