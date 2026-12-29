# 协作说明

- 从 `main` 拉分支开发，分支名用 `feature/`、`fix/`、`docs/` 等前缀。
- 提交信息写成 `type(scope): summary`，一次提交只做一件事。
- 合并前运行 `ruff check .`、`ruff format --check .` 和 `pytest -q`。
- 修改配置时同步更新 `docs/experiments.md`，结果 CSV 由 `aggregate` 生成，不手工改数。
