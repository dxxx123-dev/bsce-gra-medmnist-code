.PHONY: help install data smoke train evaluate matrix tables test lint format clean

PY ?= python

help:
	@echo "可用命令:"
	@echo "  install    安装项目与开发依赖 (pip install -e .[dev])"
	@echo "  data       下载 MedMNIST 子集"
	@echo "  smoke      1 个 epoch 的冒烟实验"
	@echo "  train      训练单个配置 (CONFIG=configs/pneumonia_ce.yaml SEED=1)"
	@echo "  evaluate   评估已训练的配置"
	@echo "  matrix     运行完整实验矩阵 (JOBS=3)"
	@echo "  tables     汇总原始结果为 CSV"
	@echo "  test       运行 pytest"
	@echo "  lint       ruff check + ruff format --check"
	@echo "  format     ruff format"
	@echo "  clean      清理缓存与生成物"

CONFIG ?= configs/pneumonia_ce.yaml
SEED ?= 1
JOBS ?= 1

install:
	$(PY) -m pip install -e ".[dev]"

data:
	$(PY) scripts/download_data.py --subset pneumoniamnist dermamnist --size 28

smoke:
	$(PY) -m bsce_gra.cli run --config configs/smoke.yaml --seed 1

train:
	$(PY) -m bsce_gra.cli train --config $(CONFIG) --seed $(SEED)

evaluate:
	$(PY) -m bsce_gra.cli evaluate --config $(CONFIG) --seed $(SEED)

matrix:
	$(PY) -m bsce_gra.cli matrix --matrix configs/matrix.yaml --jobs $(JOBS)

tables:
	$(PY) -m bsce_gra.cli aggregate --raw-dir results/raw --out-dir results/tables


test:
	$(PY) -m pytest -q

lint:
	ruff check .
	ruff format --check .

format:
	ruff format .
	ruff check --fix .

clean:
	$(PY) -c "import shutil,pathlib;[shutil.rmtree(p,ignore_errors=True) for p in ['results/raw','results/logs','.pytest_cache','.ruff_cache','htmlcov']]"
	$(PY) -c "import pathlib;[p.unlink() for p in pathlib.Path('.').rglob('*.pyc')]"
