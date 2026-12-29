# 实验记录（experiments log）

按指导书 9.3 的字段逐条记录。每条记录对应 `results/raw/<run_id>/` 下的一个目录，
可以按 `run_id` 直接定位配置、日志与指标。

## 记录模板

| 字段 | 内容 |
| --- | --- |
| 实验编号 | `<config 名>_seed<k>`，例如 `pneumonia_bsce_gra_seed1` |
| 研究问题 | 一句话说明这次运行要回答什么 |
| 唯一改动 | 相对基线改了什么；其余配置不变 |
| 环境与命令 | GPU/CPU、commit、配置路径、完整命令 |
| 结果 | 验证/测试指标、时长、峰值内存、输出文件位置 |
| 判断 | 支持/不支持假设；下一步；异常与失败说明 |

## P01 · PneumoniaMNIST 主网格

| 编号 | 研究问题 | 唯一改动 | 结果 | 判断 |
| --- | --- | --- | --- | --- |
| `pneumonia_ce_seed{1,2,3}` | 基线校准水平 | 交叉熵 | 见 `results/tables/summary_pneumoniamnist.csv` | 建立基线 |
| `pneumonia_focal_seed{1,2,3}` | Focal 是否改善校准 | 损失换为 Focal(γ=2) | 同上 | 与 BSCE-GRA 对比 |
| `pneumonia_bsce_seed{1,2,3}` | 损失级加权 | 损失换为 `ugBS·CE`（无 detach） | 同上 | 与 GRA 构成消融 |
| `pneumonia_bsce_gra_seed{1,2,3}` | 梯度级加权（主方法） | 损失换为 `stopgrad(ugBS)·CE` | 同上 | 主结论 |

## P02 · DermaMNIST 主网格

与 P01 相同，配置名替换为 `derma_*`。目的：检验 7 分类任务上结论是否保持。

## P03 · 消融

| 编号 | 研究问题 | 唯一改动 |
| --- | --- | --- |
| `pneumonia_bsce_gra_a1b1_seed{1,2,3}` | 指数 (α,β)=(1,1) 的影响 | 广义 Brier 指数 |
| `pneumonia_bsce_gra_a2b1_seed{1,2,3}` | 指数 (α,β)=(2,1) 的影响 | 广义 Brier 指数 |
| `pneumonia_resnet18s_ce_seed{1,2,3}` | 容量提升后基线如何 | 主干换 ResNet-18 |
| `pneumonia_resnet18s_bsce_gra_seed{1,2,3}` | 容量提升后方法是否仍占优 | 主干换 ResNet-18 + GRA |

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
