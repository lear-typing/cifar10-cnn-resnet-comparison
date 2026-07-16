# CIFAR-10 CNN vs. ResNet18

![Python](https://img.shields.io/badge/Python-3.10%2B-3776AB?logo=python&logoColor=white)
![PyTorch](https://img.shields.io/badge/PyTorch-2.12-EE4C2C?logo=pytorch&logoColor=white)
![Platform](https://img.shields.io/badge/Platform-Windows%2011-0078D4?logo=windows11&logoColor=white)
![CUDA](https://img.shields.io/badge/CUDA-13.2-76B900?logo=nvidia&logoColor=white)

一个面向模型对比实验的 CIFAR-10 图像分类项目：在统一的数据增强和评估流程下，对比自定义 SimpleCNN 与适配 32×32 输入的 ResNet18，分析模型深度、参数量和分类准确率之间的关系。

## 已有成果

2026-07-17 在 Windows 11、RTX 5070 Ti Laptop GPU 上复测本地存量 checkpoint：

| 模型 | 参数量 | checkpoint epoch | 测试准确率 |
| --- | ---: | ---: | ---: |
| SimpleCNN | 620,810 | 10 | **76.56%** |
| ResNet18 | 11,173,962 | 9 | **84.72%** |

ResNet18 比 SimpleCNN 高 **8.16 个百分点**，参数量约为后者的 **18 倍**。

> 上表 checkpoint 来自项目早期“每轮查看测试集并选最佳模型”的教学协议，因此属于已复现的历史基线，不作为严格无偏的最终科研结论。当前代码已升级为固定训练/验证划分：验证集选择最佳模型，测试集只在训练结束后评估一次。详见 [docs/RESULTS.md](docs/RESULTS.md)。

机器可读的历史基线记录见 [results/baseline_metrics.json](results/baseline_metrics.json)。

## 研究问题

本项目关注三个问题：

1. 在相同 CIFAR-10 数据处理条件下，更深的残差网络能带来多大的准确率提升？
2. 准确率提升需要付出多少参数量与计算开销？
3. 残差连接和适配小尺寸输入的网络改造如何影响训练？

## 模型设计

### SimpleCNN

- 3 个 Conv-BatchNorm-ReLU-MaxPool 卷积块；
- 1 个带 Dropout 的隐藏全连接层；
- 620,810 个可训练参数。

### CIFAR-10 ResNet18

标准 torchvision ResNet18 针对较大的 ImageNet 图片设计。本项目进行两项适配：

- 将首层 `7×7, stride=2` 卷积替换为 `3×3, stride=1`；
- 移除首层最大池化，避免 32×32 特征图过早下采样。

```mermaid
flowchart LR
    A["32×32 RGB"] --> B["3×3 Conv<br/>stride 1"]
    B --> C["ResNet18 残差层"]
    C --> D["Global Average Pool"]
    D --> E["10 类输出"]
```

## 严谨实验协议

当前训练流程：

1. 使用固定随机种子 `42`，从官方训练集划分 45,000 张训练图和 5,000 张验证图。
2. 训练集使用随机裁剪、水平翻转和归一化。
3. 验证集使用确定性预处理，每轮验证并按验证准确率保存最佳模型。
4. 训练完成后加载最佳验证 checkpoint，仅对 10,000 张官方测试图评估一次。
5. 新协议 checkpoint 使用 `best_<model>_validation.pth` 命名，与旧教学协议产物隔离。

## Windows 快速开始

### 1. 配置环境

```powershell
Set-Location "D:\desktop\DeepLearning\cifar10-cnn-resnet + ResNet"
powershell.exe -NoProfile -ExecutionPolicy Bypass -File ".\setup_windows.ps1"
```

需要彻底重建：

```powershell
powershell.exe -NoProfile -ExecutionPolicy Bypass -File ".\setup_windows.ps1" -Recreate
```

### 2. 快速自检

```powershell
& ".\.venv\Scripts\python.exe" ".\verify_project.py"
```

该脚本不读取数据集，会验证两个模型的参数量、输出形状和数值有效性。

### 3. 按新协议训练

训练 SimpleCNN：

```powershell
.\run_training.ps1 --model simplecnn --epochs 10
```

训练 ResNet18：

```powershell
.\run_training.ps1 --model resnet18 --epochs 10
```

输出示例：

```text
Epoch [01/10] Train Loss: ... | Validation Accuracy: ...
...
Best Validation Accuracy: ...
Final Test Accuracy: ...
```

### 4. 独立测试

```powershell
& ".\.venv\Scripts\python.exe" ".\test.py" --model simplecnn
& ".\.venv\Scripts\python.exe" ".\test.py" --model resnet18
```

`test.py` 优先读取新协议 checkpoint；若尚未重训，则回退到现有 `best_<model>.pth` 历史 checkpoint，并输出其选择协议。

### 5. 单图预测

```powershell
& ".\.venv\Scripts\python.exe" ".\predict.py" "D:\images\example.jpg" --model resnet18
```

## 项目结构

```text
cifar10-cnn-resnet-comparison/
├── docs/
│   └── RESULTS.md
├── models/
│   ├── simple_cnn.py
│   └── resnet.py
├── results/
│   └── baseline_metrics.json
├── config.py
├── utils.py
├── train.py
├── test.py
├── predict.py
├── download_wheel.py
├── verify_project.py
├── run_training.ps1
├── setup_windows.ps1
├── .gitattributes
└── .gitignore
```

本地 `data\`、`checkpoints\`、`logs\` 和 `.venv\` 均为可再生运行产物，不提交到 Git。

## 结果解释与局限

- 历史基线证明 ResNet18 在当前实现下具有明显性能优势，但其模型规模也显著增加。
- 旧 checkpoint 存在测试集参与模型选择的问题；当前代码修正了协议，但需要重新训练才能形成严格可比的新结果。
- 当前仅有单次训练结果，下一阶段应使用至少 3 个随机种子，报告平均值与标准差。
- 后续还应记录推理延迟、显存峰值和每轮训练时间，避免只比较准确率。

## 下一步

1. 在新协议下分别重训 SimpleCNN 与 ResNet18。
2. 输出训练曲线、混淆矩阵和逐类别准确率。
3. 增加 SGD/Adam、weight decay 和学习率调度器消融实验。
4. 使用多随机种子实验形成均值、标准差和可信的模型比较结论。
