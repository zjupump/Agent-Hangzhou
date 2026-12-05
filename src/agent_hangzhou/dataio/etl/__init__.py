"""dataio.etl：离线 ETL，不在运行路径上。

``postgis_export.py`` 由原 ``src/environment/spatial_database.py`` 降级而来：
它依赖 ``psycopg2`` 与 PostGIS，因此**不能**被仿真主链路 import
（由 ``scripts/check_zero_deps.py`` 与 ``scripts/check_imports.py`` 拦截）。
"""
