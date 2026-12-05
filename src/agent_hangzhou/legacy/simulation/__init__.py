"""legacy.simulation：历史调度与实验管理，未接入主链路。

``simulator.py`` 的 ``step()`` **从不调用** ``environment.step()``（环境动态是死代码），
且无随机置换、无 Phase 语义；``experiment_manager.py`` 依赖 ``yaml``、浅合并配置、
无 run_id / manifest / 指纹。两者在 Stage 1 被 ``engine/scheduler.py`` 与
``engine/experiment.py`` 取代。
"""
