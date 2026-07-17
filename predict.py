"""使用训练好的模型预测一张本地图片。"""

import argparse
from pathlib import Path

import torch
from PIL import Image
from torchvision import transforms

from config import CHECKPOINT_DIR, CIFAR10_CLASSES, CIFAR10_MEAN, CIFAR10_STD
from utils import (
    get_device,
    load_model_from_checkpoint,
    resolve_checkpoint_path,
)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="预测一张图片的 CIFAR-10 类别")
    parser.add_argument("image", type=Path, help="本地图片路径")
    parser.add_argument("--model", choices=["simplecnn", "resnet18"], required=True)
    parser.add_argument(
        "--checkpoint",
        type=Path,
        default=None,
        help=(
            "显式指定 checkpoint；默认优先使用 validation checkpoint，"
            "不存在时回退 legacy checkpoint"
        ),
    )
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    if not args.image.is_file():
        raise FileNotFoundError(f"找不到图片: {args.image.resolve()}")

    device = get_device()
    checkpoint_path = resolve_checkpoint_path(
        args.model,
        args.checkpoint,
        CHECKPOINT_DIR,
    )
    model, _ = load_model_from_checkpoint(
        checkpoint_path, device, expected_model_name=args.model
    )
    model.eval()

    # 任意尺寸的输入图片都会被转换成 CIFAR-10 使用的 32x32 RGB 图片。
    transform = transforms.Compose(
        [
            transforms.Resize((32, 32)),
            transforms.ToTensor(),
            transforms.Normalize(CIFAR10_MEAN, CIFAR10_STD),
        ]
    )
    with Image.open(args.image) as image:
        input_tensor = transform(image.convert("RGB")).unsqueeze(0).to(device)

    with torch.inference_mode():
        probabilities = torch.softmax(model(input_tensor), dim=1)[0]
        predicted_index = int(probabilities.argmax().item())

    predicted_class = CIFAR10_CLASSES[predicted_index]
    confidence = float(probabilities[predicted_index].item()) * 100
    print(f"预测类别: {predicted_class}")
    print(f"置信度: {confidence:.2f}%")


if __name__ == "__main__":
    main()
