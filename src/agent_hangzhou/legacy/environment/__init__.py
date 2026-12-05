"""legacy.environment：历史环境模块，未接入主链路。

已知问题（Stage 0 保留原样，Stage 1 重写）：
- ``city_environment.py`` 构造即连接 PostGIS（硬依赖 ``psycopg2``），
  ``query_accessibility`` 传入 ``origin == destination``（语义错误）；
- ``dynamic_environment.py`` 五个 update 方法全是占位，且从未被调用；
- ``gis_utils.py`` 的 ``convert_crs_wkt`` 签名可疑、``point_distance`` 未做投影；
- ``base_environment.py`` 没有任何子类继承，``snapshot()`` 不含状态。
"""
