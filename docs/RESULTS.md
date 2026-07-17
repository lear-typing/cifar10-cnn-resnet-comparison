# CIFAR-10 模型对比实验报告

## 实验标识

| 项目 | SimpleCNN | ResNet18 |
| --- | --- | --- |
| run ID | `20260717_203009_simplecnn_seed42` | `20260717_203457_resnet18_seed42` |
| 最佳 checkpoint | `best_simplecnn_validation.pth` | `best_resnet18_validation.pth` |
| Git commit | `717b7c30a3bc6a0679debd080e0be592de292c81` | 同左 |
| 协议版本 | `validation-split-v1` | 同左 |
| 运行日期 | 2026-07-17 | 2026-07-17 |

## 环境与统一配置

| 项目 | 值 |
| --- | --- |
| 操作系统 | Windows 11 专业版 64 位 |
| GPU | NVIDIA GeForce RTX 5070 Ti Laptop GPU |
| Python | 3.13.7 |
| PyTorch | 2.12.1+cu132 |
| torchvision | 0.27.1+cu132 |
| CUDA runtime | 13.2 |
| 随机种子 | 42 |
| 数据划分 | 45,000 训练 / 5,000 验证 / 10,000 测试 |
| epochs / batch size | 10 / 128 |
| optimizer | Adam |
| learning rate / weight decay | 0.001 / 0.0 |
| scheduler | none |

验证集用于逐 epoch 评估和选择最佳 checkpoint。测试集只在完整训练结束、重新加载最佳验证 checkpoint 后评估一次，未参与模型选择。

## 主要结果

| 模型 | 参数量 | 最佳 epoch | 最佳验证准确率 | 测试 loss | 最终测试准确率 | Macro-F1 |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| SimpleCNN | 620,810 | 9 | 75.82% | 0.7044 | **75.34%** | 0.7504 |
| ResNet18 | 11,173,962 | 9 | 87.12% | 0.4217 | **86.34%** | 0.8623 |

ResNet18 提升 11.00 个准确率百分点，参数量是 SimpleCNN 的 18.00 倍。每增加一个准确率百分点，对应约 959,377 个额外参数。该比值只是当前两点对照的描述性指标，不代表普遍的缩放规律。

![正式结果对比](../results/figures/model_accuracy_comparison.png)

## 训练过程

| 模型 | 完整流程耗时 | 平均 epoch 耗时 | 训练峰值 CUDA 显存 | 最佳 epoch 后变化 |
| --- | ---: | ---: | ---: | --- |
| SimpleCNN | 264.93 s | 25.25 s | 190.92 MiB | epoch 10 验证准确率降至 75.66% |
| ResNet18 | 350.76 s | 33.59 s | 819.88 MiB | epoch 10 验证准确率降至 86.12% |

两模型都在 epoch 9 达到最高验证准确率，正式测试使用的也是对应 epoch 9 checkpoint，而不是最后一个 epoch 的权重。

### SimpleCNN

![SimpleCNN 训练曲线](../results/figures/simplecnn_training_curves.png)

### ResNet18

![ResNet18 训练曲线](../results/figures/resnet18_training_curves.png)

## 逐类别结果

下表中的类别准确率等价于该类别 recall；CIFAR-10 测试集每类包含 1,000 张图片。

| 类别 | SimpleCNN | ResNet18 | 提升 |
| --- | ---: | ---: | ---: |
| airplane | 79.8% | 90.9% | +11.1 pp |
| automobile | 87.8% | 94.1% | +6.3 pp |
| bird | 59.8% | 80.4% | +20.6 pp |
| cat | 44.1% | 65.1% | +21.0 pp |
| deer | 82.9% | 91.9% | +9.0 pp |
| dog | 71.1% | 83.4% | +12.3 pp |
| frog | 77.8% | 88.3% | +10.5 pp |
| horse | 81.9% | 84.1% | +2.2 pp |
| ship | 88.8% | 93.7% | +4.9 pp |
| truck | 79.4% | 91.5% | +12.1 pp |

![逐类别准确率](../results/figures/per_class_accuracy_comparison.png)

ResNet18 在全部 10 个类别上均高于 SimpleCNN，最大提升出现在 cat（+21.0 pp）与 bird（+20.6 pp）。horse 的提升最小（+2.2 pp），说明 SimpleCNN 在该类别上已经取得相对较高的召回率。

## 混淆矩阵与错误分析

| 模型 | 最大非对角混淆 | 样本数 |
| --- | --- | ---: |
| SimpleCNN | cat → dog | 249 |
| ResNet18 | cat → dog | 131 |

![SimpleCNN 混淆矩阵](../results/figures/confusion_matrix_simplecnn.png)

![ResNet18 混淆矩阵](../results/figures/confusion_matrix_resnet18.png)

两模型最突出的错误方向都是将 cat 预测为 dog。ResNet18 将这一方向的错误从 249 降到 131，但 cat 仍然是其最低类别准确率（65.1%），表明细粒度动物类别仍是当前模型的主要误差来源。SimpleCNN 还较明显地将 bird 预测为 deer（141 次）。

## 推理与模型成本

基准在同一 CUDA 设备上执行，使用 20 次预热和 100 次同步计时。

| 模型 | checkpoint 大小 | batch 1 延迟 | batch 128 延迟 | batch 128 吞吐 | 基准峰值 CUDA 显存 |
| --- | ---: | ---: | ---: | ---: | ---: |
| SimpleCNN | 2.38 MiB | 0.986 ms | 1.007 ms | 127,101 images/s | 70.25 MiB |
| ResNet18 | 42.70 MiB | 4.024 ms | 9.661 ms | 13,249 images/s | 312.38 MiB |

在本机环境中，ResNet18 的 batch 1 延迟约为 SimpleCNN 的 4.08 倍，checkpoint 约为 17.94 倍。基准结果会受到 GPU 频率、后台负载、软件版本和 batch 大小影响，因此主要用于本次同机相对比较。

## 实验产物索引

- 正式训练记录：
  - [`20260717_203009_simplecnn_seed42.json`](../results/runs/20260717_203009_simplecnn_seed42.json)
  - [`20260717_203457_resnet18_seed42.json`](../results/runs/20260717_203457_resnet18_seed42.json)
- 正式评估记录：
  - [`20260717_203009_simplecnn_seed42_evaluation.json`](../results/evaluations/20260717_203009_simplecnn_seed42_evaluation.json)
  - [`20260717_203457_resnet18_seed42_evaluation.json`](../results/evaluations/20260717_203457_resnet18_seed42_evaluation.json)
- [性能基准 JSON](../results/benchmarks/model_benchmark.json)
- [跨模型汇总 JSON](../results/summary.json)
- [正式图表目录](../results/figures/)

## 历史基线与方法学边界

早期存量 checkpoint 的复测结果为：

| 模型 | 历史测试准确率 |
| --- | ---: |
| SimpleCNN | **76.56%** |
| ResNet18 | **84.72%** |

旧训练代码每个 epoch 都查看官方测试集，并用测试准确率选择 checkpoint，因此这些数值只作为 legacy baseline 保留。当前 75.34% 与 86.34% 来自验证集选模后的单次最终测试，协议不同，不能把两组数值直接解释为模型随代码版本的退步或提升。

## 局限与下一步

- 本次仅运行 seed 42，不能报告均值、标准差或显著性。
- 当前结论只覆盖 10 epochs、Adam、无 scheduler、weight decay 0.0 的统一预算。
- checkpoint 中保存了 Git SHA；由于任务要求不自动 commit，本次 SHA 表示训练时仓库的 HEAD，正式代码与结果仍需由维护者按阶段提交。
- 下一步应至少运行 3 个随机种子，再对 optimizer、weight decay 和 scheduler 进行单变量消融。
