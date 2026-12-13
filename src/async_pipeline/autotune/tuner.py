"""实测微调：解析代价模型给出的是估计值，autotune 对 top-K 候选做真实计时。

课堂场景下的轻量实现：不用 Triton 的 autotune 装饰器（编译期固定），
而是在运行时对候选逐一 warmup + 计时，取最小耗时（最稳）者。
"""

from typing import List, Tuple

import torch

from ...common.workload import Workload
from ..kernel import attention_forward
from ..pipeline import PipelineConfig


def _bench(q, k, v, cfg: PipelineConfig, causal: bool,
           warmup: int, repeat: int) -> float:
    for _ in range(warmup):
        attention_forward(q, k, v, cfg, causal=causal)
    torch.cuda.synchronize()
    best = float("inf")
    for _ in range(repeat):
        _, _, ms = attention_forward(q, k, v, cfg, causal=causal)
        best = min(best, ms)
    return best


def tune_topk(
    workload: Workload,
    q: torch.Tensor, k: torch.Tensor, v: torch.Tensor,
    candidates: List[PipelineConfig],
    warmup: int = 3,
    repeat: int = 5,
) -> Tuple[PipelineConfig, float]:
    """对候选联合配置逐一实测，返回 (最快配置, 耗时 ms)。"""
    results: List[Tuple[float, PipelineConfig]] = []
    for cfg in candidates:
        # persistent 调度的 CTA 池在 select() 阶段统一设置；此处若未设置则按总块数
        if cfg.schedule == "persistent" and not cfg.num_ctas:
            cfg.num_ctas = 0  # kernel 层按总块数处理
        ms = _bench(q, k, v, cfg, workload.causal, warmup, repeat)
        results.append((ms, cfg))
    best_ms, best_cfg = min(results, key=lambda x: x[0])
    return best_cfg, best_ms
