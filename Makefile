# Agent-Hangzhou 常用命令
#
# 用 .RECIPEPREFIX 代替 TAB 缩进：避免在 Windows / 跨编辑器场景下 TAB 被替换成空格
# 而导致 make 报 "missing separator"。需要 GNU make >= 3.82。
#
# 没有 make 时可直接执行每条命令下方的 python 行（见 README「如何验证」）。

.RECIPEPREFIX := >
.DEFAULT_GOAL := help
PY ?= python
export PYTHONPATH := src
export PYTHONIOENCODING := utf-8

.PHONY: help test lint check-imports check-zero-deps check-empty check repro repro-full ci

help: ## 显示可用命令
> @echo "make test             运行单元测试（标准库 unittest，零依赖）"
> @echo "make lint             语法检查（compileall）"
> @echo "make check-imports    依赖方向检查（下层不得 import 上层）"
> @echo "make check-zero-deps  核心链路零第三方依赖检查"
> @echo "make check-empty      禁止空文件入库"
> @echo "make check            以上四项门禁"
> @echo "make repro            v2：8 情景重复运行比对"
> @echo "make repro-full       同 repro（当前无 v2 golden）"
> @echo "make ci               全部（test + lint + check + repro）"

test: ## 单元测试
> $(PY) -m unittest discover -s tests -t . -v

lint: ## 语法检查
> $(PY) -m compileall -q src tests scripts

check-imports: ## 依赖方向
> $(PY) scripts/check_imports.py

check-zero-deps: ## 零第三方依赖
> $(PY) scripts/check_zero_deps.py

check-empty: ## 禁止空文件
> $(PY) scripts/check_no_empty_files.py


check: check-imports check-zero-deps check-empty ## 四项架构门禁

repro: ## 当前模型的重复运行检查
> $(PY) scripts/verify_repro_v2.py

repro-full: ## 当前与 repro 相同
> $(PY) scripts/verify_repro_v2.py

ci: test lint check repro ## 与 GitHub Actions 一致
