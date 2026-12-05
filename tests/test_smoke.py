"""Stage 0 冒烟测试：包结构与「主包不得拖入 legacy」这一条架构约束。

真正的机制测试在 Stage 1 随 ``mvp_loop`` 迁移进来（A08 的 41 项回归测试）。
本文件的作用是让 CI 从第一天起就有可执行内容，而不是「0 项测试也算绿」。
"""

from __future__ import annotations

import sys
import unittest
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parents[1]
SRC = REPO_ROOT / "src"
if str(SRC) not in sys.path:
    sys.path.insert(0, str(SRC))


class TestPackageLayout(unittest.TestCase):
    def test_package_imports(self) -> None:
        import agent_hangzhou

        self.assertTrue(agent_hangzhou.__version__)
        self.assertIn("不预测杭州未来", agent_hangzhou.__doc__)

    def test_layer_directories_exist(self) -> None:
        pkg = SRC / "agent_hangzhou"
        for name in ("core", "dataio", "env", "legacy"):
            self.assertTrue((pkg / name).is_dir(), f"缺少目录 {name}")

    def test_importing_package_does_not_pull_legacy(self) -> None:
        """主包 import 不得连带加载 legacy（否则依赖方向检查会被绕过）。"""
        for mod in [m for m in sys.modules if m.startswith("agent_hangzhou.legacy")]:
            del sys.modules[mod]
        import importlib

        importlib.import_module("agent_hangzhou")
        leaked = [m for m in sys.modules if m.startswith("agent_hangzhou.legacy")]
        self.assertEqual(leaked, [], f"主包 import 意外加载了 legacy：{leaked}")

    def test_spatial_calculator_is_stdlib_only(self) -> None:
        """env 层当前唯一的实现必须能只靠标准库导入。"""
        import agent_hangzhou.env.spatial_calculator as sc

        self.assertTrue(hasattr(sc, "SpatialCalculator"))


if __name__ == "__main__":
    unittest.main()
