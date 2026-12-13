"""创新点2 顶层：联合配置（分块 + 流水 + 调度）的数据结构与运行入口。"""

from dataclasses import dataclass, asdict
from typing import Any, Dict, Optional

import torch

from .kernel import attention_forward


@dataclass
class PipelineConfig:
    """"分块参数 + 流水参数 + 调度策略"的联合配置。

    block_m / block_n / block_d : 分块参数（Q 块、K/V 块、头维度块，d 整块常驻）
    num_stages                  : 流水参数（软件流水深度，cp.async 重叠加载与计算）
    num_warps                   : 流水参数（每 CTA 的 warp 数，影响 occupancy）
    schedule                    : 调度策略 'dynamic'（每块一个 CTA）或
                                  'persistent'（固定 CTA 池循环取块，尾部负载均衡）
    num_ctas                    : persistent 调度的 CTA 池大小（0 表示取全部块数）
    """

    block_m: int = 64
    block_n: int = 64
    block_d: int = 64
    num_stages: int = 2
    num_warps: int = 4
    schedule: str = "dynamic"
    num_ctas: int = 0

    def to_dict(self) -> Dict[str, Any]:
        return asdict(self)

    def describe(self) -> str:
        return (
            f"分块: BLOCK_M={self.block_m} BLOCK_N={self.block_n} BLOCK_D={self.block_d} | "
            f"流水: num_stages={self.num_stages} num_warps={self.num_warps} | "
            f"调度: {self.schedule}" + (f" (CTAs={self.num_ctas})" if self.schedule == "persistent" else "")
        )


def run_attention(
    q: torch.Tensor,
    k: torch.Tensor,
    v: torch.Tensor,
    cfg: PipelineConfig,
    sm_scale: Optional[float] = None,
    causal: Optional[bool] = None,
):
    """按联合配置运行内核，返回 (out, lse, elapsed_ms)。"""
    return attention_forward(q, k, v, cfg, sm_scale=sm_scale, causal=causal)
