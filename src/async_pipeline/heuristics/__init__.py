"""启发式规则：对搜索空间做剪枝，筛掉明显不可行/不划算的联合配置。"""

from .rules import enumerate_candidates, pick_block_d, persistent_ctas

__all__ = ["enumerate_candidates", "pick_block_d", "persistent_ctas"]
