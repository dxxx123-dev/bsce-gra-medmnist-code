# 数据说明（data）

## 来源

| 数据集 | 版本 | 官方链接 | 许可证 | 取得日期 |
| --- | --- | --- | --- | --- |
| PneumoniaMNIST | MedMNIST v2（`medmnist==3.0.2` 自带） | https://medmnist.com/ | CC BY 4.0 | 2026-11-11 |
| DermaMNIST | MedMNIST v2（`medmnist==3.0.2` 自带） | https://medmnist.com/ | CC BY 4.0 | 2026-11-11 |

两个子集均来自 MedMNIST v2 基准（Yang et al., *Scientific Data*, 2023），原始影像分别为
儿童胸部 X 光片与皮肤镜图像。仓库**不提交任何原始数据**，只提交下载脚本与划分说明。

## 获取方式

```bash
python scripts/download_data.py --subset pneumoniamnist dermamnist --size 28
```

数据默认落在 `data/medmnist/`（已在 `.gitignore` 中排除）。首次运行训练脚本时也会自动下载。

## 规模与划分

| 子集 | 类别 | train | val | test | 本项目的 val 切分 |
| --- | --- | --- | --- | --- | --- |
| PneumoniaMNIST | 2（normal / pneumonia） | 4708 | 524 | 624 | 262 `val_sel` + 262 `val_cal` |
| DermaMNIST | 7 | 7007 | 1002 | 2005 | 501 `val_sel` + 501 `val_cal` |

`val` 的切分按类别分层、由运行种子控制（`bsce_gra.data._stratified_split`），切分结果写入
每次运行的 `data_stats.json`，可复算。

## 分辨率

主实验使用 28×28（MedMNIST 原生分辨率）。MedMNIST 也提供 64/128 版本，本项目未使用，
原因与影响写入报告的「与论文设置的差异」表。

## 使用边界

这是公开基准上的算法实验，不构成任何临床验证；数据中可能存在的采集偏差不应被解释为
模型能力。
