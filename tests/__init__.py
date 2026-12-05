"""测试包。

分层（Stage 1 逐步补齐）::

    tests/unit/          每个模块一个文件
    tests/property/      Hypothesis 属性测试（仅开发依赖）
    tests/integration/   端到端最小闭环
    tests/regression/    A08 的 TC-* 回归案例（41 项，不得减少）
    tests/invariants/    I1–I12 与 7 个必报诊断量
    tests/architecture/  依赖方向、零第三方依赖、参数表同步
    tests/golden/        版本化的指纹与关键指标（v1 = A08 基线，v2 = 缺陷修复后）

约定：所有测试用标准库 ``unittest`` 编写，这样在没有任何第三方依赖的机器上也能跑；
pytest 也能直接收集它们。
"""
