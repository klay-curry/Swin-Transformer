# Flower Classification Project

本项目是一个基于 Swin Transformer 的花卉图像分类项目，旨在提供一个高性能的基线模型和完整的预测工作流。

## 项目结构

```text
.
├── src/                # 源代码目录
│   ├── dataset.py      # 数据集加载与预处理
│   ├── model.py        # 模型定义（EfficientNet 等）
│   ├── model_swin.py   # Swin Transformer 模型定义
│   ├── train_swin.py   # 训练脚本
│   ├── predict.py      # 预测脚本
│   └── utils.py        # 工具函数
├── model/              # 模型权重与配置文件
│   ├── best_model.pth  # 训练好的最佳模型权重 (需单独下载)
│   └── config.json     # 模型配置文件
├── requirements.txt    # 项目依赖
└── README.md           # 项目说明文档
```

## 环境配置

1.  克隆项目：
    ```bash
    git clone <your-repository-url>
    cd submission
    ```

2.  安装依赖：
    ```bash
    pip install -r requirements.txt
    ```

## 使用方法

### 1. 模型预测

使用训练好的模型对测试集进行预测：

```bash
python src/predict.py <测试集目录> <输出CSV路径>
```

示例：
```bash
python src/predict.py ./data/test ./results/submission.csv
```

### 2. 模型训练

如果您需要重新训练模型，可以使用以下命令：

```bash
python src/train_swin.py
```

训练脚本支持自动保存检查点、Early Stopping 以及多种数据增强方式（Mixup, Cutmix）。

## 模型架构

本项目主要采用了 **Swin Transformer** (Shifted Windows Transformer) 架构，这是一种在计算机视觉任务中表现优异的层级式 Vision Transformer。

主要特性：
- **多尺度特征融合**: 提取不同层级的特征。
- **难样本挖掘**: 训练过程中关注损失较大的样本。
- **数据增强**: 集成了 Mixup 和 Cutmix 以提高泛化能力。

## 注意事项

- 模型权重文件 (`.pth`) 由于体积较大，未直接包含在 Git 仓库中。请确保在运行预测前，`model/` 目录下已放置相应的权重文件。
- 建议使用 NVIDIA GPU 进行训练和推理以获得最佳性能。

## 许可证

[MIT License](LICENSE)
