# bsce-gra-medmnist

本项目是课程项目四的复现代码，在 PneumoniaMNIST 和 DermaMNIST 上比较 CE、Focal、BSCE 和 BSCE-GRA 四种训练目标，并评估校准与选择性预测。

## 方法

- CE：交叉熵基线。
- Focal：按样本置信度加权的交叉熵。
- BSCE：用广义 Brier 不确定性对 CE 做损失级加权。
- BSCE-GRA：用 stop-gradient 固定权重，对 CE 梯度加权。

广义 Brier 不确定性写为 `ugBS(p,y) = (Σ_c |p_c - y_c|^β)^(α/β)`，默认 α=β=2，此时等于经典 Brier score。

训练之后在独立校准集上拟合温度 T，并在测试集上计算 Accuracy、Macro-F1、AUROC、NLL、Brier、ECE、AURC 和 AUGRC 等指标。数据的 train/val/test 划分以及验证集再切分见 `data/README.md`。

## 环境

- Python 3.10–3.12（本项目使用 3.12）
- PyTorch >= 2.1，CPU 或 CUDA 均可
- 其他依赖见 `pyproject.toml`

## 安装

```bash
python -m venv .venv
# Windows: .venv\Scripts\Activate.ps1
# Linux/macOS: source .venv/bin/activate
python -m pip install --upgrade pip
python -m pip install torch torchvision
python -m pip install -e ".[dev]"
```

如果无法执行 editable 安装，先运行 `python -m pip install -r requirements.txt`，再设置 `PYTHONPATH=src`。

需要逐位还原依赖时用锁定文件（`pip install -r requirements.lock`）。该锁定文件由
Python 3.12.6、CPU 版 PyTorch 2.16.0 的环境 `pip freeze` 生成，并已在该环境通过
`ruff check .`、`ruff format --check .` 与 `pytest`（38 项全部通过）。

## 数据

```bash
python scripts/download_data.py --subset pneumoniamnist dermamnist --size 28
```

数据默认下载到 `data/medmnist/`，该目录不会提交。仓库里只保留下载脚本和说明。

## 快速运行

```bash
# 1 个 epoch 的冒烟测试
python -m bsce_gra.cli run --config configs/smoke.yaml --seed 1

# 单个完整实验
python -m bsce_gra.cli run --config configs/pneumonia_bsce_gra.yaml --seed 1

# 全部实验：10 个配置 × 3 个种子 = 30 次运行
python -m bsce_gra.cli matrix --matrix configs/matrix.yaml --jobs 3

# 将原始结果汇总成表格
python -m bsce_gra.cli aggregate --raw-dir results/raw --out-dir results/tables

# 生成报告里的图（输入是上一步的 results/raw，需在全部实验之后执行）
python scripts/make_figures.py --raw-dir results/raw --out-dir results/figures
```

每次实验会在 `results/raw/<name>_seed<k>/` 下保存配置、训练日志、检查点、指标和预测结果。不同的子命令可以通过 `--help` 查看参数。

### 预期输出

| 步骤 | 位置 | 预期内容 |
| --- | --- | --- |
| 冒烟运行 | `results/smoke/smoke_seed1/` | 7 个文件：`config.yaml`、`data_stats.json`、`history.jsonl`、`metrics.json`、`model.pt`、`predictions.npz`、`timing.json`；终端末尾打印一份含 `ece`、`aurc`、`coverage@risk_0.05` 等字段的 JSON |
| 单个完整实验 | `results/raw/<config>_seed<k>/` | 同上 7 个文件；`history.jsonl` 有 25 行（每 epoch 一行）；PneumoniaMNIST 单次约 180 秒，DermaMNIST 约 265 秒（CPU） |
| 全部实验 | `results/raw/` | 30 个 `<config>_seed<k>/` 目录（10 个配置 × 3 个种子），`--jobs 3` 在 CPU 上约 30–35 分钟 |
| 汇总 | `results/tables/` | `runs.csv`（逐 run，含 `parameters`、`train_seconds`、`temperature`）、`summary_pneumoniamnist.csv`、`summary_dermamnist.csv`、`selective_summary.csv`、`temperature_size.csv` 与 `temperature_size_summary.csv`、`bootstrap.json` |
| 绘图 | `results/figures/` | 11 张 PNG：两个子集的可靠性图、风险—覆盖曲线、训练曲线、误差—置信度分布，加 `ece_bars.png`、`accuracy_vs_ece.png`、`exponent_ablation.png` |

绘图脚本的输入是 `results/raw/<run>/metrics.json` 与 `predictions.npz`，这两个文件不入库（见 `.gitignore`），所以必须在 `matrix` 之后运行；只传入单次运行的目录时，缺少的子集和消融图会被跳过，实际只生成 6 张。仓库里已提交的 `results/figures/` 即由上述流程生成，可直接对照。

## 实验结果

PneumoniaMNIST（3 个种子，均值 ± 标准差）：

| 方法 | Accuracy | NLL | ECE(%) |
| --- | --- | --- | --- |
| CE | 0.879 ± 0.005 | 0.624 | 9.76 ± 0.50 |
| Focal | 0.876 ± 0.002 | 0.305 | 4.97 ± 0.22 |
| BSCE | 0.884 ± 0.010 | 0.294 | 3.55 ± 0.64 |
| BSCE-GRA | 0.871 ± 0.008 | 0.297 | 4.46 ± 0.63 |

DermaMNIST：

| 方法 | Accuracy | NLL | ECE(%) |
| --- | --- | --- | --- |
| CE | 0.784 ± 0.004 | 0.613 | 6.11 ± 0.59 |
| Focal | 0.777 ± 0.006 | 0.616 | 5.93 ± 1.06 |
| BSCE | 0.778 ± 0.007 | 0.627 | 8.56 ± 0.52 |
| BSCE-GRA | 0.774 ± 0.003 | 0.631 | 7.73 ± 0.60 |

PneumoniaMNIST 上三种加权目标的 ECE 都低于 CE，但 BSCE-GRA 没有优于 BSCE；DermaMNIST 上 CE 的 ECE 最低。因此复现了加权改善校准的趋势，但没有复现论文中梯度级加权优于损失级加权的排序。

## 测试和代码检查

```bash
ruff check .
ruff format --check .
pytest -q
```

测试覆盖指标公式、损失函数梯度、配置校验、数据划分和一次小型训练流程。

## 目录

```
configs/     实验配置
data/        数据说明
docs/        架构和实验记录
scripts/     数据下载、批量实验和结果汇总
src/bsce_gra/ 主要代码
tests/       单元测试和集成测试
```

## 分工

- 詹欣炜 202425310724：数据与评测、模型与训练
- 董欣 202425330103：实验执行、结果汇总与分析、报告写作

## 已知问题

- 只使用了 28×28 分辨率和 25 轮训练，结果不能和论文中的 CIFAR/Tiny-ImageNet 结果直接比较。
- 原计划的主干容量消融没有跑完。
- CPU 上 AMP 不启用，训练时间只用于本机内部的横向比较。
- 这是公开数据集上的算法实验，不是临床验证。

## 来源和许可

主论文：Jinxu Lin et al., *Uncertainty Weighted Gradients for Model Calibration*, CVPR 2025，代码：https://github.com/Jinxu-Lin/BSCE-GRA （MIT）。

数据集：MedMNIST v2，Yang et al., *Scientific Data*, 2023，CC BY 4.0。

指标：Guo et al., ICML 2017（ECE/温度缩放）；Traub et al., NeurIPS 2024（选择性分类评估）。

本项目代码使用 MIT 许可，见 `LICENSE`。
