"""mechanisms：选择、筛选、匹配等行为机制（纯函数优先）。

Stage 1 已接入：
- ``choices``：通勤惩罚、匹配得分、效用、softmax / Gumbel 采样、筛选评分；
- ``matching``：延迟接受与阻塞对诊断。

机制层**不得** import ``engine``（唯一例外是 ``TYPE_CHECKING`` 下的类型注解）。
所有随机采样必须显式传入 ``random.Random``，禁止使用全局随机源。
"""
