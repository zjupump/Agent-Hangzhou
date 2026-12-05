"""engine：仿真编排层。

Stage 1 已接入：
- ``simulation``：Simulation 主体（Phase 编排、状态转移、指标、不变量、指纹）；
- ``scenarios``：8 个情景覆盖项与 ``build_config``；
- ``runner``：单次运行与结果写出。

``simulation.step()`` 的 Phase 顺序就是 A08 ``state_transition.md`` 的顺序，
Stage 1 不得调整；Stage 2 修复调度不变性时必须先冻结 v1 指纹。
"""
