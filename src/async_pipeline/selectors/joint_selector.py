"""联合选择器：创新点2 的决策核心。

输入 GPU 硬件参数 + 负载形状，输出"分块参数 + 流水参数 + 调度策略"的联合配置：

  1. 启发式规则生成候选集（SRAM 预算、warp 负载等剪枝）；
  2. 解析代价模型对候选排序（IO/计算/occupancy/重叠效率）；
  3. 可选 autotune：对 top-K 候选做实测计时，选实测最快者；
  4. persistent 调度自动计算 CTA 池大小（每 SM 驻留数 × SM 数，不超过总块数）。
"""

from dataclasses import dataclass, field
from typing import Any, Dict, List, Optional, Tuple

from ...common.workload import Workload
from ..cost_model.latency_model import CostModel
from ..heuristics.rules import enumerate_candidates, persistent_ctas
from ..pipeline import PipelineConfig

DEFAULT_HYPER = {}
DEFAULT_CMODEL_PARAMS = {}


@dataclass
class SelectionResult:
    cfg: PipelineConfig
    metrics: Dict[str, Any]
    source: str                                  # 'cost_model' 或 'autotune'
    ranking: List[Tuple[PipelineConfig, float]] = field(default_factory=list)

    def summary(self) -> str:
        m = self.metrics
        lines = [
            "联合配置（分块 + 流水 + 调度）:",
            f"  分块: BLOCK_M={self.cfg.block_m}  BLOCK_N={self.cfg.block_n}  BLOCK_D={self.cfg.block_d}",
            f"  流水: num_stages={self.cfg.num_stages}（cp.async 重叠深度）  num_warps={self.cfg.num_warps}",
            f"  调度: {self.cfg.schedule}"
            + (f"（CTA 池 = {self.cfg.num_ctas}）" if self.cfg.schedule == "persistent" else ""),
            f"  选择依据: {self.source}",
        ]
        if m:
            lines += [
                f"  预估时延: {m.get('est_ms')} ms   实测利用率修正后计算 {m.get('t_compute_ms')} ms / 暴露 IO {m.get('t_io_ms')} ms",
                f"  SRAM: {m.get('smem_bytes')} B   每 SM 驻留 CTA: {m.get('ctas_per_sm')}   GPU 利用率: {m.get('utilization')}",
                f"  HBM 访问: {m.get('io_gb')} GB   块数: {m.get('num_tiles')}（causal 有效 {m.get('eff_tiles')}）   尾部块: {m.get('tail_blocks')}",
            ]
        return "\n".join(lines)


class JointSelector:
    """联合选择器：启发式 + 代价模型 +（可选）autotune。"""

    def __init__(
        self,
        gpu: Dict[str, Any],
        search_space: Dict[str, Any],
        hparams: Optional[Dict[str, Any]] = None,
        cmodel_params: Optional[Dict[str, Any]] = None,
    ):
        self.gpu = gpu
        self.search_space = search_space
        self.hparams = hparams or DEFAULT_HYPER
        self.cmodel = CostModel(gpu, cmodel_params or DEFAULT_CMODEL_PARAMS)

    def candidates(self, workload: Workload) -> List[PipelineConfig]:
        return enumerate_candidates(self.search_space, workload, self.gpu, self.hparams, self.cmodel)

    def rank(self, workload: Workload,
             cands: Optional[List[PipelineConfig]] = None) -> List[Tuple[PipelineConfig, Dict[str, Any]]]:
        """代价模型排序：返回 (配置, 指标) 按 est_ms 升序。"""
        cands = cands if cands is not None else self.candidates(workload)
        scored = []
        for cfg in cands:
            est = self.cmodel.estimate(cfg, workload)
            if est is not None:
                scored.append((cfg, est))
        scored.sort(key=lambda x: x[1]["est_ms"])
        return scored

    def select(self, workload: Workload, use_autotune: bool = False,
               qkv: Optional[Dict[str, Any]] = None, autotune_topk: int = 3,
               schedule: Optional[str] = None) -> SelectionResult:
        """主入口：选出最优联合配置。

        use_autotune=True 时，对代价模型 top-K 候选做实测计时（需要 qkv 张量）。
        schedule 指定 'dynamic' / 'persistent' 时，只在该调度策略内选择
        （用于对比两种调度策略的实测时延）。
        """
        scored = self.rank(workload)
        if schedule is not None:
            scored = [x for x in scored if x[0].schedule == schedule]
        if not scored:
            raise RuntimeError("没有可行配置：请放宽 search_space 或 heuristics 参数")

        source = "cost_model"
        # persistent 候选先补全 CTA 池大小，便于展示与实测
        for c, _m in scored:
            if c.schedule == "persistent" and not c.num_ctas:
                c.num_ctas = persistent_ctas(c, workload, self.gpu, self.cmodel)
        ranking: List[Tuple[PipelineConfig, float]] = [(c, m["est_ms"]) for c, m in scored]

        if use_autotune:
            assert qkv is not None, "autotune 需要传入 Q/K/V 张量"
            from ..autotune.tuner import tune_topk
            top = scored[:max(autotune_topk, 3)]
            best_cfg, best_ms = tune_topk(workload, qkv["q"], qkv["k"], qkv["v"], [c for c, _ in top])
            for cfg, m in scored:
                if cfg == best_cfg:
                    scored = [(cfg, m)] + [x for x in scored if x[0] != cfg]
                    break
            source = "autotune"

        cfg, metrics = scored[0]

        # persistent 调度：自动计算 CTA 池大小
        if cfg.schedule == "persistent":
            cfg.num_ctas = persistent_ctas(cfg, workload, self.gpu, self.cmodel)

        return SelectionResult(cfg=cfg, metrics=metrics, source=source, ranking=ranking)
