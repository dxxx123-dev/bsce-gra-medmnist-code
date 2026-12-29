# 实验设置

## 数据

- PneumoniaMNIST：二分类，28×28，官方 train/val/test。
- DermaMNIST：7 分类，28×28，官方 train/val/test。
- 官方验证集按类别分层切成两半：选择集用于观察训练，校准集用于拟合温度 T。
- 测试集只在最终评估时读取，不参与训练、早停或温度拟合。

增强：旋转 ±10°、平移 ±5%、20% 概率高斯模糊；不使用水平翻转。

## 训练

四种损失使用相同设置：SGD，momentum 0.9，Nesterov，权重衰减 5e-4，学习率 0.05，2 轮线性 warmup 后余弦退火，批大小 128，训练 25 轮。

默认配置中关闭早停（`early_stop_patience: 0`），保存最后一轮权重（`select: final`）。这样四种损失使用相同的训练轮数。

## 实验矩阵

- 主实验：PneumoniaMNIST、DermaMNIST 上分别跑 CE、Focal、BSCE、BSCE-GRA，各 3 个种子。
- 加权位置消融：同一数据集上比较 BSCE（损失级加权）和 BSCE-GRA（梯度级加权）。
- 指数消融：在 PneumoniaMNIST 上比较 (α, β) 为 (1,1)、(2,1)、(2,2)。
- 校准集规模：在 25%、50%、100% 校准集上重新拟合温度 T。
- 每个设置 3 个种子，共 30 次主实验和指数消融运行。

## 指标

- 分类：Accuracy、Macro-F1、AUROC；PneumoniaMNIST 另报敏感度和特异度。
- 校准：NLL、Brier、ECE（15 个等宽箱）、自适应 ECE、MCE。
- 选择性预测：AURC、AUGRC、覆盖率 80%/90%/100% 时的风险，以及 5% 风险预算下的覆盖率。
- 统计：3 个种子的均值和标准差；差异用 2000 次配对 bootstrap 计算 95% 区间。

## 误差分析

主要看 PneumoniaMNIST 正确/错误样本的置信度分布、两类敏感度/特异度差异，以及 DermaMNIST 少数类的召回情况。原计划的主干容量消融没有执行。
