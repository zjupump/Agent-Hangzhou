"""legacy.interaction：历史交互模块（社交网络、经济），未接入主链路。

``communication.py`` 的 ``broadcast`` 只构造消息列表、不实际投递；
``economy.py`` 的 ``resolve_market_conflict`` 恒返回 ``resolved: True``（假实现）。
两者计划在 V2 重写后迁往 ``mechanisms/network/`` 与 ``mechanisms/market/``。
"""
