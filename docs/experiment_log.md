# 实验记录（experiments log）

按指导书 9.3 的字段逐条记录。每条记录对应 `results/raw/<run_id>/` 下的一个目录，
可以按 `run_id` 直接定位配置、日志与指标。

## 运行环境

- 代码版本：`v1.0.0` 标签（PR #1 合并后的 `main`）。`results/` 下的指标与日志由 `77403c2` 产出，其后仅新增绘图模块、matplotlib 依赖与文档，训练、评测与汇总代码未变。
- 软件：Windows，Python 3.12.6，PyTorch 2.16.0（CPU 构建），NumPy 2.5.5；完整依赖见 `requirements.lock`。
- 硬件：CPU，无 GPU（`optim.amp: false`），因此 `peak_gpu_memory_mb` 恒为 0。
- 配方：种子 1/2/3；25 epoch；`optim.select: final`（不做早停）；batch 128；lr 0.05；weight decay 5e-4；ECE 分箱 15。
- 数值位置：逐 run 在 `results/tables/runs.csv`；分组均值在 `summary_pneumoniamnist.csv` 与 `summary_dermamnist.csv`；选择性预测在 `selective_summary.csv`；校准集规模在 `temperature_size*.csv`；配对 bootstrap 区间在 `bootstrap.json`。

## 记录模板

| 字段 | 内容 |
| --- | --- |
| 实验编号 | `<config 名>_seed<k>`，例如 `pneumonia_bsce_gra_seed1` |
| 研究问题 | 一句话说明这次运行要回答什么 |
| 唯一改动 | 相对基线改了什么；其余配置不变 |
| 环境与命令 | 机器、commit、配置路径、完整命令 |
| 结果 | 测试指标、时长、输出文件位置 |
| 判断 | 支持/不支持假设；下一步；异常与失败说明 |

## P01 · PneumoniaMNIST 主网格（12 次运行）

命令：`python -m bsce_gra.cli run --config configs/<配置>.yaml --seed <k>`，`k ∈ {1,2,3}`；
机器与软件版本同上节，未做温度缩放时报告原始指标。

| 编号 | 研究问题 | 唯一改动 | 结果（3 种子均值 ± 标准差） | 判断 |
| --- | --- | --- | --- | --- |
| `pneumonia_ce_seed{1,2,3}` | 基线校准水平 | 交叉熵 | Acc 0.879 ± 0.005，ECE 9.76 ± 0.50%，单次训练约 187 s | 建立基线；高置信度箱明显过度自信 |
| `pneumonia_focal_seed{1,2,3}` | 样本级加权能否改善校准 | 损失换为 Focal(γ=2) | Acc 0.876 ± 0.002，ECE 4.97 ± 0.22% | 支持，但幅度小于损失级与梯度级加权 |
| `pneumonia_bsce_seed{1,2,3}` | 损失级加权 | 损失换为 `ugBS·CE`（不减梯度） | Acc 0.884 ± 0.010，ECE 3.55 ± 0.64%，单次约 183 s | 本子集 ECE 最低；与 GRA 构成"权重位置"消融 |
| `pneumonia_bsce_gra_seed{1,2,3}` | 梯度级加权（主方法） | 损失换为 `stopgrad(ugBS)·CE` | Acc 0.871 ± 0.008，ECE 4.46 ± 0.63%，单次约 179 s | 优于 CE 与 Focal，未优于 BSCE，未复现论文排序（见报告 5.3） |

## P02 · DermaMNIST 主网格（12 次运行）

命令与 P01 相同，配置名替换为 `configs/derma_*.yaml`。目的：检验 7 分类任务上结论是否保持。

| 编号 | 研究问题 | 唯一改动 | 结果（3 种子均值 ± 标准差） | 判断 |
| --- | --- | --- | --- | --- |
| `derma_ce_seed{1,2,3}` | 基线校准水平 | 交叉熵 | Acc 0.784 ± 0.004，ECE 6.11 ± 0.59% | 基线 |
| `derma_focal_seed{1,2,3}` | 样本级加权能否改善校准 | Focal(γ=2) | Acc 0.777 ± 0.006，ECE 5.93 ± 1.06% | 略优于 CE |
| `derma_bsce_seed{1,2,3}` | 损失级加权 | `ugBS·CE` | Acc 0.778 ± 0.007，ECE 8.56 ± 0.52% | 反而变差，与 PneumoniaMNIST 上的方向相反 |
| `derma_bsce_gra_seed{1,2,3}` | 梯度级加权 | `stopgrad(ugBS)·CE` | Acc 0.774 ± 0.003，ECE 7.73 ± 0.60%，单次约 265 s | 介于 CE 与 BSCE 之间 |

## P03 · 消融（9 次运行完成，ResNet 容量消融未完成）

| 编号 | 研究问题 | 唯一改动 | 结果 | 判断 |
| --- | --- | --- | --- | --- |
| `pneumonia_bsce_gra_a1b1_seed{1,2,3}` | 指数 (α,β)=(1,1) 的影响 | 广义 Brier 指数 | Acc 0.883 ± 0.012，ECE 7.10 ± 1.18% | 度量退化为接近 L1 型，校准明显变差 |
| `pneumonia_bsce_gra_a2b1_seed{1,2,3}` | 指数 (α,β)=(2,1) 的影响 | 广义 Brier 指数 | Acc 0.875 ± 0.025，ECE 3.11 ± 0.50% | 全网格最低 ECE，比 (2,2) 低 1.35 个百分点 |
| `pneumonia_resnet18s_ce_seed{1,2,3}` | 容量提升后基线如何 | 主干换 ResNet-18 | 未获得结果：3 次运行都在 epoch 1 后中止，日志见 `results/logs/pneumonia_resnet18s_ce_seed{1,2,3}.log`（0.5–1.1 KB） | 配置未入库；CPU 上单次估时超过 1 小时，超出课程预算 |
| `pneumonia_resnet18s_bsce_gra_seed{1,2,3}` | 容量提升后方法是否仍占优 | ResNet-18 + GRA | 未执行：仓库内没有对应配置与日志 | 与上一行同因，报告第 6 节已说明 |

## 补充分析

- 校准集规模：`results/tables/temperature_size.csv`（逐 run 记录）与 `temperature_size_summary.csv`（按 25%/50%/100% 汇总，已剔除指数消融行）；主设置 100% 校准集时 T = 0.602、温度缩放后 ECE = 7.59%，与报告表 8 的 100% 行一致。
- 种子波动：`results/tables/bootstrap.json` 存配对 bootstrap 区间，三种加权目标相对 CE 的 ECE 差值 95% 区间均不含 0。
- 计时：`runs.csv` 的 `train_seconds` 与 `seconds_per_epoch` 为同一台 CPU 上的墙钟时间，仅用于本机内部横向比较。

## 已记录的失败与修正（写进报告的过程证据）

1. **数据管线瓶颈**：初版用 `torchvision.transforms` 逐样本处理，CPU 上 3 个并发进程时
   每 epoch 约 36 秒，其中大部分时间花在 PIL 变换而非卷积。改为「预处理后的内存张量 +
   按 batch 施加几何增强」后降到 7.5 秒/epoch，且增强对所有损失完全一致。
2. **早停引入的噪声**：初版用 `val_sel` 的 NLL 早停，在 262 个样本上最佳 epoch 落在
   第 4–5 轮且种子间抖动大，不同损失被「选到」的 epoch 不同，混入了比较。
   改为固定 25 epoch 取末轮（`optim.select: final`），并在报告中说明。
3. **增强模块写错**：第一次改 batch 增强时误用了 `torch.nn.functional`，
   导致 `AttributeError: module 'torch.nn.functional' has no attribute 'affine'`，
   被矩阵日志 `results/logs/*.log` 记录下来后修正为 `torchvision.transforms.v2.functional`。
