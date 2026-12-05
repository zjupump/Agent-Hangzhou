"""env：空间环境层。

计划内容（Stage 1 / PR 1-5）：``spatial``（由 ``spatial_calculator`` 提升）、
``od``（OD 矩阵）、``accessibility``（累积机会 / Hansen 重力）、``dynamics``（租金、岗位、吸引力）、
``crs_guard``（坐标系统一入口：内部 WGS-84，显示 GCJ-02）、``cache``。

当前只有 ``spatial_calculator.py``（713 行，纯标准库，含 Dijkstra/A*/OD 预计算/缓存），
它尚未接入主链路，Stage 1 会把它提升为 ``spatial.py``。
"""
