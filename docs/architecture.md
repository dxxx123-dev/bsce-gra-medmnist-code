# 代码结构

数据流程：

```
MedMNIST
  -> data.build_datasets
  -> train / 选择集 / 校准集 / 测试集
  -> train.py 训练
  -> evaluate.py 评估
  -> aggregate.py 汇总表格
```

数据加载后先在内存中转成张量，避免每个 epoch 都经过 PIL 预处理。训练时的旋转、平移和模糊按批次施加，四种损失使用同一套增强。

主要模块：

- `config.py`：配置类和 YAML 读取。
- `data.py`：数据下载、加载、验证集再划分。
- `models.py`：SmallCNN 和 ResNet-18 分类模型。
- `losses.py`：CE、Focal、BSCE、BSCE-GRA。
- `metrics.py`：Accuracy、AUROC、NLL、Brier、ECE 等。
- `selective.py`：风险—覆盖曲线、AURC、AUGRC。
- `calibration.py`：温度缩放。
- `train.py`：训练循环、优化器、检查点和日志。
- `evaluate.py`：测试集评估、推理延迟和梯度检查。
- `runner.py`：用子进程运行实验矩阵。
- `aggregate.py`：汇总逐次实验结果并做 bootstrap。

一次实验会保存 `config.yaml`、`history.jsonl`、`timing.json`、`model.pt`、`metrics.json` 和 `predictions.npz`。`model.pt` 保存默认设置下最后一轮的权重。
