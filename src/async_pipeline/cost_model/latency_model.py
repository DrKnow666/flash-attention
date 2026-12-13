"""解析代价模型：给定联合配置与负载形状，估计 kernel 时延与关键资源占用。

模型分四步（全部是可在汇报里逐项解释的解析式）：
  1. SRAM 占用：Q 块常驻 + K/V 按流水级数双缓冲 + P 矩阵（fp32）；
     超出每 SM 共享内存上限的配置直接判为不可行；
  2. occupancy：由 num_warps 与 SRAM 占用共同决定每 SM 可驻留的 CTA 数；
  3. HBM 访问量：Q 块读一次，K/V 每块读一次，乘以流水重叠效率（num_stages
     越大，暴露在外的 IO 时延越小）；
  4. 时延估计：est = max(计算时间, 暴露 IO 时间) + 启动开销，并考虑
     "CTA 总数能否填满 GPU"的利用率修正。
"""

from typing import Any, Dict, Optional

from ...common.workload import Workload
from ..pipeline import PipelineConfig


def _cdiv(a: int, b: int) -> int:
    return (a + b - 1) // b


DEFAULT_PARAMS = {
    # 流水深度 → 加载/计算重叠效率（1 级无重叠，深流水 IO 几乎全被掩盖）
    "overlap_efficiency": {1: 0.60, 2: 0.85, 3: 0.92, 4: 0.95},
    "launch_overhead_us": 6.0,        # kernel 启动与 grid 调度开销
    "min_utilization": 0.35,          # 块数不足以填满 GPU 时的利用率下限
}


class CostModel:
    """解析时延模型。参数从 configs/rules/async_pipeline/cost_model/*.yaml 读取。"""

    def __init__(self, gpu: Dict[str, Any], params: Optional[Dict[str, Any]] = None):
        self.gpu = gpu
        p = dict(DEFAULT_PARAMS)
        if params:
            p.update(params)
        self.params = p

    # ------------------------------------------------------------------
    def smem_bytes(self, cfg: PipelineConfig) -> int:
        """估算该配置的共享内存占用（字节）。"""
        bytes_per_elem = 2  # fp16
        q_block = cfg.block_m * cfg.block_d * bytes_per_elem
        kv_stages = cfg.num_stages * (cfg.block_n * cfg.block_d * bytes_per_elem * 2)
        p_matrix = cfg.block_m * cfg.block_n * 4  # exp 阶段以 fp32 保存
        return q_block + kv_stages + p_matrix

    def ctas_per_sm(self, cfg: PipelineConfig) -> int:
        """由线程数与 SRAM 共同限制的每 SM 可驻留 CTA 数。"""
        by_threads = self.gpu["max_threads_per_sm"] // (32 * cfg.num_warps)
        smem = self.smem_bytes(cfg)
        by_smem = max(1, self.gpu["smem_per_sm_bytes"] // smem) if smem > 0 else by_threads
        return max(1, min(by_threads, by_smem))

    def estimate(self, cfg: PipelineConfig, workload: Workload) -> Optional[Dict[str, Any]]:
        """返回估计指标字典；配置不可行（SRAM 超限）时返回 None。"""
        gpu = self.gpu
        N, D = workload.seq_len, workload.head_dim

        smem = self.smem_bytes(cfg)
        if smem > gpu["smem_per_sm_bytes"]:
            return None

        # ---- 块数与有效块数 ----
        # grid 按 Q 块一维展开：每 CTA 循环扫 K/V 块。
        # causal 下 Q 块 m 只扫 (m+1) 个 K 块，总工作量约为全量的 (num_pid_m+1)/(2*num_pid_m)
        num_pid_m = _cdiv(N, cfg.block_m)
        num_pid_n = _cdiv(N, cfg.block_n)
        num_tiles = num_pid_m
        causal_factor = (num_pid_m + 1) / (2 * num_pid_m) if workload.causal else 1.0
        eff_tiles = max(1.0, num_tiles * causal_factor)

        # ---- 每块一个 CTA（dynamic 调度）：能否填满 GPU ----
        ctas_per_sm = self.ctas_per_sm(cfg)
        gpu_cta_cap = gpu["sm_count"] * ctas_per_sm
        utilization = min(1.0, gpu_cta_cap / eff_tiles)
        utilization = max(utilization, self.params["min_utilization"])

        # ---- HBM 访问量：Q 块各读一次 + K/V 块随循环各读一次 ----
        q_bytes = num_pid_m * cfg.block_m * D * 2
        kv_blocks = num_pid_m * (num_pid_m + 1) / 2 if workload.causal else num_pid_m * num_pid_n
        kv_bytes = kv_blocks * (cfg.block_n * D * 2 * 2)
        io_gb = (q_bytes + kv_bytes) / 1e9

        # ---- 计算量 ----
        flops = workload.flops
        tflops = gpu.get("fp16_tflops", 165.0)
        t_compute_ms = flops / (tflops * 1e12) * 1000.0 / utilization

        # ---- 暴露 IO 时间：重叠效率随流水深度上升 ----
        overlap = self.params["overlap_efficiency"].get(
            cfg.num_stages, self.params["overlap_efficiency"][4])
        hbm_gbps = gpu.get("hbm_gbps", 1008.0)
        t_io_ms = io_gb / hbm_gbps * 1000.0 * (1.0 / overlap - 1.0)
        # 上式为"未被流水掩盖而暴露在外的净 IO 时延"

        est_ms = max(t_compute_ms, t_io_ms) + self.params["launch_overhead_us"] / 1000.0

        tail = (N % cfg.block_n != 0) or (N % cfg.block_m != 0)
        return {
            "smem_bytes": smem,
            "ctas_per_sm": ctas_per_sm,
            "num_tiles": num_tiles,
            "eff_tiles": round(eff_tiles),
            "utilization": round(utilization, 3),
            "io_gb": round(io_gb, 3),
            "t_compute_ms": round(t_compute_ms, 3),
            "t_io_ms": round(t_io_ms, 3),
            "est_ms": round(est_ms, 3),
            "tail_blocks": tail,
            # 尾部块存在时，persistent 调度可跳过无效块/轮流消化小块
            "persistent_friendly": tail or workload.causal,
        }


def estimate(gpu: Dict[str, Any], cfg: PipelineConfig, workload: Workload,
             params: Optional[Dict[str, Any]] = None) -> Optional[Dict[str, Any]]:
    """便捷函数：等价于 CostModel(gpu, params).estimate(cfg, workload)。"""
    return CostModel(gpu, params).estimate(cfg, workload)
