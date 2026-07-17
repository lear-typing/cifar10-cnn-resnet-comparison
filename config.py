"""集中存放项目默认配置。"""

from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parent
DATA_DIR = PROJECT_ROOT / "data"
CHECKPOINT_DIR = PROJECT_ROOT / "checkpoints"
RESULTS_DIR = PROJECT_ROOT / "results" / "runs"
EVALUATIONS_DIR = PROJECT_ROOT / "results" / "evaluations"
BENCHMARKS_DIR = PROJECT_ROOT / "results" / "benchmarks"
FIGURES_DIR = PROJECT_ROOT / "results" / "figures"
SUMMARY_PATH = PROJECT_ROOT / "results" / "summary.json"
PROTOCOL_VERSION = "validation-split-v1"

CIFAR10_CLASSES = (
    "airplane",
    "automobile",
    "bird",
    "cat",
    "deer",
    "dog",
    "frog",
    "horse",
    "ship",
    "truck",
)

# CIFAR-10 训练集的常用均值和标准差。
CIFAR10_MEAN = (0.4914, 0.4822, 0.4465)
CIFAR10_STD = (0.2470, 0.2435, 0.2616)

DEFAULT_BATCH_SIZE = 128
DEFAULT_EPOCHS = 10
DEFAULT_LEARNING_RATE = 1e-3
DEFAULT_WEIGHT_DECAY = 0.0
DEFAULT_NUM_WORKERS = 2  # Windows 本地磁盘使用两个数据加载进程。
DEFAULT_SEED = 42
DEFAULT_VALIDATION_SIZE = 5000
