"""适配 CIFAR-10 小尺寸图片的 ResNet18。"""

from torch import nn
from torchvision.models import resnet18


def create_resnet18(num_classes: int = 10) -> nn.Module:
    """创建 ResNet18，并把 ImageNet 输入层改成适合 32x32 图片的形式。"""
    model = resnet18(weights=None)

    # 原版 7x7、stride=2 的卷积会过早缩小 CIFAR-10 图片。
    model.conv1 = nn.Conv2d(
        3, 64, kernel_size=3, stride=1, padding=1, bias=False
    )
    model.maxpool = nn.Identity()
    model.fc = nn.Linear(model.fc.in_features, num_classes)
    return model
