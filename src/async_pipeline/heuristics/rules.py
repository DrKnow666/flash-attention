"""启发式规则：候选联合配置的生成与剪枝。

规则来源（对应 configs/rules/async_pipeline/heuristics/*.yaml）：
  - SRAM 预算：共享内存占用不得超过每 SM 上限的 smem_budget_fraction；
  - 块不小于序列：块比序列还大只会浪费，直接剪掉；
  - warp 负载下限：BLOCK_M × BLOCK_N 至少覆盖 min_tile_per_warp × num_warps；
  - causal 方形偏好（可选）：三角网格下方形块浪费最少。
"""

from itertools import product
from typing import Any, Dict, List, Optional

from ...common.workload import Workload
from ..cost_model.latency_model import CostModel
from ..pipeline import PipelineConfig


def pick_block_d(head_dim: int, block_d_candidates: Optional[List[int]] = None) -> int:
    """按头维度选 BLOCK_D：取不小于 head_dim 的最小候选（整块常驻，避免 d 维掩码）。"""
    if block_d_candidates:
        for bd in sorted(block_d_candidates):
            if bd >= head_dim:
                return bd
    return head_dim


def enumerate_candidates(
    search_space: Dict[str, Any],
    workload: Workload,
    gpu: Dict[str, Any],
    hparams: Optional[Dict[str, Any]] = None,
    cmodel: Optional[CostModel] = None,
) -> List[PipelineConfig]:
    """遍历搜索空间，输出通过全部启发式规则的候选联合配置。"""
    hp = hparams or {}
    cm = cmodel or CostModel(gpu)

    smem_budget = int(gpu["smem_per_sm_bytes"] * hp.get("smem_budget_fraction", 0.95))
    min_tile_per_warp = hp.get("min_tile_per_warp", 16)
    square_only = hp.get("causal_prefer_square", False) and workload.causal

    block_d = pick_block_d(workload.head_dim, search_space.get("block_d"))

    cands: List[PipelineConfig] = []
    for bm in search_space.get("block_m", [64]):
        if bm > workload.seq_len:
            continue
        for bn in search_space.get("block_n", [64]):
            if bn > workload.seq_len:
                continue
            if square_only and bm != bn:
                continue
            for ns in search_space.get("num_stages", [2]):
                for nw in search_space.get("num_warps", [4]):
                    for sched in search_space.get("schedule", ["dynamic"]):
                        cfg = PipelineConfig(
                            block_m=bm, block_n=bn, block_d=block_d,
                            num_stages=ns, num_warps=nw, schedule=sched,
                        )
                        if cm.smem_bytes(cfg) > smem_budget:
                            continue  # SRAM 超预算
                        if bm * bn < min_tile_per_warp * nw:
                            continue  # 每 warp 负载过低
                        cands.append(cfg)
    return cands


def persistent_ctas(cfg: PipelineConfig, workload: Workload,
                    gpu: Dict[str, Any], cmodel: Optional[CostModel] = None) -> int:
    """persistent 调度的 CTA 池大小：每 SM 驻留 CTA 数 × SM 数，且不超过总块数。

    注意：grid 按 Q 块一维展开，总块数 = num_pid_m。
    """
    cm = cmodel or CostModel(gpu)
    total = (workload.seq_len + cfg.block_m - 1) // cfg.block_m
    return min(total, gpu["sm_count"] * cm.ctas_per_sm(cfg))
