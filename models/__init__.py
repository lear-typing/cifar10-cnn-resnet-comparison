"""项目中可用的模型。"""

from .resnet import create_resnet18
from .simple_cnn import SimpleCNN

__all__ = ["SimpleCNN", "create_resnet18"]
