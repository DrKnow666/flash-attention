"""代价模型：对候选联合配置做解析时延估计（IO/计算/SRAM/occupancy）。"""

from .latency_model import CostModel, estimate

__all__ = ["CostModel", "estimate"]
