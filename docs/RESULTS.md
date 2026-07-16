# 模型对比实验结果

## 历史基线复测

2026-07-17 使用当前 Windows/CUDA 环境重新加载两个本地 checkpoint，并完整遍历 CIFAR-10 的 10,000 张测试图片：

| 模型 | 参数量 | checkpoint epoch | 测试准确率 |
| --- | ---: | ---: | ---: |
| SimpleCNN | 620,810 | 10 | **76.56%** |
| ResNet18 | 11,173,962 | 9 | **84.72%** |

ResNet18 的准确率高 8.16 个百分点，参数量约为 SimpleCNN 的 18 倍。

## 重要的方法学说明

这两个存量 checkpoint 由早期教学版训练代码生成。旧代码每个 epoch 都在官方测试集上评估，并用测试准确率选择最佳 checkpoint。这样会让测试集间接参与模型选择，因此 84.72% 和 76.56% 只能视为已复现的历史基线，不能作为严格无偏的最终模型比较结论。

当前代码已升级为 `validation-split-v1`：

| 数据 | 样本数 | 用途 |
| --- | ---: | --- |
| 训练集 | 45,000 | 梯度更新 |
| 验证集 | 5,000 | 每轮评估、选择最佳 checkpoint |
| 测试集 | 10,000 | 训练结束后最终评估一次 |

新 checkpoint 使用以下名称，避免覆盖旧产物：

```text
checkpoints/best_simplecnn_validation.pth
checkpoints/best_resnet18_validation.pth
```

## 复测命令

```powershell
Set-Location "D:\desktop\DeepLearning\cifar10-cnn-resnet + ResNet"
& ".\.venv\Scripts\python.exe" ".\verify_project.py"
& ".\.venv\Scripts\python.exe" ".\test.py" --model simplecnn
& ".\.venv\Scripts\python.exe" ".\test.py" --model resnet18
```

## 当前环境

| 项目 | 值 |
| --- | --- |
| 操作系统 | Windows 11 专业版 64 位 |
| GPU | NVIDIA GeForce RTX 5070 Ti Laptop GPU |
| PyTorch | 2.12.1+cu132 |
| CUDA runtime | 13.2 |
| 随机种子 | 42 |

## 阶段性结论

- 更深的 ResNet18 在历史基线上明显优于 SimpleCNN，说明残差结构具备进一步研究价值。
- ResNet18 的参数量显著更大，后续不能只报告准确率，还应同时比较训练时间、推理延迟和显存占用。
- 严格比较必须在同一验证集协议、随机种子和训练预算下重新训练两个模型。
- 单次运行无法反映随机初始化与数据顺序带来的方差，正式结论应汇总多个随机种子。

## 下一轮实验记录要求

每次实验至少记录：

- commit SHA；
- 模型名称与参数量；
- 随机种子；
- optimizer、学习率、weight decay、batch size 和 epoch；
- 最佳验证准确率与最终测试准确率；
- 训练耗时、显存峰值；
- checkpoint 文件名；
- 结果解释和下一步假设。

以上字段能让提交历史、代码版本和实验结论形成一一对应关系。
