# CIFAR-10 CNN vs. ResNet18

![Python](https://img.shields.io/badge/Python-3.13-3776AB?logo=python&logoColor=white)
![PyTorch](https://img.shields.io/badge/PyTorch-2.12-EE4C2C?logo=pytorch&logoColor=white)
![Platform](https://img.shields.io/badge/Platform-Windows%2011-0078D4?logo=windows11&logoColor=white)
![CUDA](https://img.shields.io/badge/CUDA-13.2-76B900?logo=nvidia&logoColor=white)

一个可复现、可追溯的 CIFAR-10 模型对比实验。在相同数据划分、增强方式、训练预算与模型选择协议下，对比自定义 SimpleCNN 和适配 32×32 输入的 ResNet18，并记录准确率、逐类别指标、训练成本与推理性能。

## 研究问题

- 在相同 CIFAR-10 数据、训练预算和验证集选模协议下，ResNet18 相比轻量 SimpleCNN 能获得多大准确率收益？
- 这部分收益对应多少额外参数、训练时间、显存和推理延迟？
- 两种模型的主要类别错误是否一致，模型容量增加后哪些类别改善最明显？

## 模型设计

| 模型 | 实现摘要 | 参数量 |
| --- | --- | ---: |
| SimpleCNN | 3 个 Conv-BatchNorm-ReLU-MaxPool 块和带 Dropout 的分类头 | 620,810 |
| ResNet18 | torchvision ResNet18；首层改为 3×3、stride 1，并移除初始最大池化以适配 32×32 输入 | 11,173,962 |

本次工作未修改两个模型的既有结构，所有对比均基于仓库当前实现。

## 正式实验结果

2026-07-17 使用 `validation-split-v1` 协议、随机种子 42 和 NVIDIA GeForce RTX 5070 Ti Laptop GPU 完成两个模型各 10 epochs 的对照实验。

| 模型 | 参数量 | 最佳 epoch | 最佳验证准确率 | 最终测试准确率 | Macro-F1 |
| --- | ---: | ---: | ---: | ---: | ---: |
| SimpleCNN | 620,810 | 9 | 75.82% | **75.34%** | 0.7504 |
| ResNet18 | 11,173,962 | 9 | 87.12% | **86.34%** | 0.8623 |

ResNet18 的最终测试准确率高 **11.00 个百分点**，参数量约为 SimpleCNN 的 **18.00 倍**。本次单种子实验表明，更大的残差网络获得了较大的准确率收益，同时带来更高的训练显存、模型体积和推理延迟。

![模型结果对比](results/figures/model_accuracy_comparison.png)

训练曲线：

- [SimpleCNN](results/figures/simplecnn_training_curves.png)
- [ResNet18](results/figures/resnet18_training_curves.png)

详细逐类别指标、混淆矩阵、基准数据和误差分析见 [docs/RESULTS.md](docs/RESULTS.md)。机器可读汇总见 [results/summary.json](results/summary.json)。

## 逐类别表现与混淆矩阵

![逐类别准确率对比](results/figures/per_class_accuracy_comparison.png)

ResNet18 在 10 个类别上均高于 SimpleCNN；提升最大的是 cat（+21.0 pp）和 bird（+20.6 pp）。两模型最常见的单一错误方向都是 cat → dog，分别出现 249 次和 131 次。

| SimpleCNN | ResNet18 |
| --- | --- |
| ![SimpleCNN 混淆矩阵](results/figures/confusion_matrix_simplecnn.png) | ![ResNet18 混淆矩阵](results/figures/confusion_matrix_resnet18.png) |

## 实验协议

| 项目 | 配置 |
| --- | --- |
| 数据划分 | 45,000 训练 / 5,000 验证 / 10,000 测试 |
| 随机种子 | 42 |
| 训练预算 | 10 epochs，batch size 128 |
| 优化器 | Adam，learning rate 0.001，weight decay 0.0 |
| 学习率调度 | 无 |
| checkpoint 选择 | 每轮验证，按最高验证准确率保存 |
| 最终测试 | 训练完成后加载最佳验证 checkpoint，仅评估一次 |
| 代码版本 | `717b7c30a3bc6a0679debd080e0be592de292c81` |

训练集使用随机裁剪、水平翻转和标准化；验证集与测试集使用确定性标准化。新协议 checkpoint 使用 `best_<model>_validation.pth`，加载时仅在新协议文件不存在的情况下回退到历史 `best_<model>.pth`。

## 模型与成本对比

| 指标 | SimpleCNN | ResNet18 |
| --- | ---: | ---: |
| 参数量 | 620,810 | 11,173,962 |
| checkpoint 大小 | 2.38 MiB | 42.70 MiB |
| 完整训练流程耗时 | 264.93 s | 350.76 s |
| 平均每 epoch | 25.25 s | 33.59 s |
| 训练峰值 CUDA 显存 | 190.92 MiB | 819.88 MiB |
| batch 1 推理延迟 | 0.986 ms | 4.024 ms |
| batch 128 吞吐 | 127,101 images/s | 13,249 images/s |

推理基准使用 CUDA、20 次预热和 100 次计时；数值依赖硬件、驱动和运行时负载，不应直接外推到其他设备。

## 历史基线

项目早期存量 checkpoint 的复测结果为 SimpleCNN **76.56%**、ResNet18 **84.72%**。旧代码曾在每个 epoch 查看官方测试集并按测试准确率选择模型，因此这两个数值只作为 legacy baseline 保留，不与当前严格协议结果混用，也不作为正式结论。

机器可读的历史记录位于 [results/baseline_metrics.json](results/baseline_metrics.json)。

## Windows 复现

以下命令假定 PowerShell 已进入仓库目录。

配置或重建环境：

```powershell
powershell.exe -NoProfile -ExecutionPolicy Bypass -File ".\setup_windows.ps1"
powershell.exe -NoProfile -ExecutionPolicy Bypass -File ".\setup_windows.ps1" -Recreate
```

运行不依赖 CIFAR-10 数据集的快速自检：

```powershell
& ".\.venv\Scripts\python.exe" ".\verify_project.py"
```

按正式协议训练：

```powershell
.\run_training.ps1 --model simplecnn --epochs 10 --optimizer adam --scheduler none
.\run_training.ps1 --model resnet18 --epochs 10 --optimizer adam --scheduler none
```

生成正式评估、性能基准和图表：

```powershell
& ".\.venv\Scripts\python.exe" ".\evaluation.py" --model simplecnn
& ".\.venv\Scripts\python.exe" ".\evaluation.py" --model resnet18
& ".\.venv\Scripts\python.exe" ".\benchmark.py" --overwrite
& ".\.venv\Scripts\python.exe" ".\generate_report.py" --overwrite
```

独立测试或单图预测：

```powershell
& ".\.venv\Scripts\python.exe" ".\test.py" --model resnet18
& ".\.venv\Scripts\python.exe" ".\predict.py" ".\example.jpg" --model resnet18
```

## 实验产物

- `checkpoints/`：最佳验证 checkpoint，包含模型状态、验证指标、超参数、参数量、Git SHA 和协议版本；该目录不提交到 Git。
- `results/runs/`：每次完整训练的原子 JSON 记录，包含代码版本、环境、超参数、逐 epoch 指标和最终测试结果。
- `results/evaluations/`：逐类别 precision、recall、F1、accuracy 和混淆矩阵。
- `results/benchmarks/`：推理延迟、吞吐、模型大小和峰值显存。
- `results/figures/`：由真实记录生成的训练曲线、混淆矩阵和对比图。
- `results/summary.json`：本次正式对照实验的机器可读汇总。

## 项目结构

```text
cifar10-cnn-resnet-comparison/
├── docs/
│   └── RESULTS.md
├── models/
│   ├── simple_cnn.py
│   └── resnet.py
├── results/
│   ├── benchmarks/
│   ├── evaluations/
│   ├── figures/
│   ├── runs/
│   ├── baseline_metrics.json
│   └── summary.json
├── benchmark.py
├── config.py
├── download_wheel.py
├── evaluation.py
├── experiment_tracking.py
├── generate_report.py
├── predict.py
├── test.py
├── train.py
├── utils.py
├── verify_project.py
├── run_training.ps1
└── setup_windows.ps1
```

`data/`、`checkpoints/`、`logs/` 和 `.venv/` 是本地可再生产物，不提交到 Git。

## 结果边界与后续工作

- 当前正式结果只有 seed 42 的单次运行，不能估计随机波动或统计显著性。
- 两个模型的容量和计算量差异较大，本实验结论只适用于当前训练预算和数据处理配置。
- cat 与 dog 是两模型最突出的混淆方向；后续可从数据增强、标签相似性和错误样本分布进一步分析。
- 后续应运行至少 3 个随机种子并报告均值、标准差；再分别进行 optimizer、weight decay 与 scheduler 的受控消融。
