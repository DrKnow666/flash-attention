#!/usr/bin/env python3
"""创新点2 对照实验脚本：流水深度、分块大小、调度策略 × 序列长度。

运行：
    venv/bin/python scripts/bench_compare.py                # 全部三组 + SDPA 基线
    venv/bin/python scripts/bench_compare.py --no-append    # 只打印，不写入结果文件

输出：终端打印 markdown 表格；默认追加写入
    docs/reports/async_pipeline/results12-13.txt
"""

import argparse
import datetime
import os
import sys
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(PROJECT_ROOT))


def _setup_cpath() -> None:
    """Triton 编译 cuda_utils.so 需要 Python.h（头文件在 tools/python3.12-headers/）。"""
    try:
        tools = Path(sys.executable).resolve().parents[2]
        hdr = tools / "python3.12-headers" / "usr" / "include"
        if (hdr / "python3.12" / "Python.h").is_file():
            os.environ.setdefault("CPATH", f"{hdr}:{hdr / 'python3.12'}")
    except Exception:
        pass


_setup_cpath()

import torch  # noqa: E402

from src.common import Workload, detect_gpu_profile  # noqa: E402
from src.async_pipeline import PipelineConfig, run_attention  # noqa: E402
from src.async_pipeline.cost_model.latency_model import CostModel  # noqa: E402
from src.async_pipeline.heuristics.rules import persistent_ctas  # noqa: E402


def bench_min(fn, rep: int = 5) -> float:
    """预热一次后重复 rep 次，取最小耗时（ms）。"""
    fn()
    torch.cuda.synchronize()
    best = float("inf")
    for _ in range(rep):
        best = min(best, fn())
    return best


def sdpa_ms(q, k, v, causal, rep: int = 5) -> float:
    def once():
        s = torch.cuda.Event(enable_timing=True)
        e = torch.cuda.Event(enable_timing=True)
        s.record()
        torch.nn.functional.scaled_dot_product_attention(q, k, v, is_causal=causal)
        e.record()
        torch.cuda.synchronize()
        return s.elapsed_time(e)

    once()  # warmup
    return min(once() for _ in range(rep))


def check_err(q, k, v, cfg, causal) -> float:
    out, _lse, _ms = run_attention(q, k, v, cfg, causal=causal)
    ref = torch.nn.functional.scaled_dot_product_attention(q, k, v, is_causal=causal)
    return (out - ref).abs().max().item()


def main(argv=None):
    args = parse_args(argv)
    gpu = detect_gpu_profile(gpu_profiles_dir=PROJECT_ROOT / "configs" / "gpu_profiles")
    cmodel = CostModel(gpu)
    lines: list = []
    now = datetime.datetime.now().strftime("%Y-%m-%d %H:%M")

    def pr(s=""):
        print(s)
        lines.append(s)

    pr(f"## 对照实验（补充，{now}）")
    pr("")
    pr("环境：RTX 4090 / torch 2.15.0+cu132 / triton 3.9.0；负载 batch=4 heads=32 head_dim=64 fp16；"
       "计时取 5 次最小，已排除 JIT 编译。")
    pr("")

    # ================= 组 A：流水深度对照 =================
    pr("### A. 流水深度 num_stages 对照（causal，seq=2048，BM=64 BN=64 warps=4 dynamic）")
    pr("")
    pr("| num_stages | 时延 ms | 与 SDPA 最大误差 |")
    pr("|---|---|---|")
    wl = Workload(batch=4, heads=32, seq_len=2048, head_dim=64, causal=True)
    qkv = wl.make_qkv()
    q, k, v = qkv["q"], qkv["k"], qkv["v"]
    for ns in (1, 2, 3, 4):
        cfg = PipelineConfig(block_m=64, block_n=64, block_d=64,
                             num_stages=ns, num_warps=4, schedule="dynamic")
        ms = bench_min(lambda: run_attention(q, k, v, cfg, causal=True)[2])
        err = check_err(q, k, v, cfg, True)
        pr(f"| {ns} | {ms:.3f} | {err:.3e} |")
    pr("")

    # ================= 组 B：分块大小扫描 =================
    pr("### B. 分块大小扫描（causal，seq=2048，stages=2 warps=4 dynamic）")
    pr("")
    pr("| BLOCK_M×BLOCK_N | 时延 ms | 与 SDPA 最大误差 | SRAM 估算 |")
    pr("|---|---|---|---|")
    for bm, bn in ((32, 32), (32, 64), (64, 32), (64, 64), (64, 128), (128, 64), (128, 128)):
        cfg = PipelineConfig(block_m=bm, block_n=bn, block_d=64,
                             num_stages=2, num_warps=4, schedule="dynamic")
        smem = cmodel.smem_bytes(cfg)
        if smem > gpu["smem_per_sm_bytes"]:
            pr(f"| {bm}×{bn} | 跳过（超 SRAM 上限） | - | {smem // 1024} KB |")
            continue
        try:
            ms = bench_min(lambda: run_attention(q, k, v, cfg, causal=True)[2])
            err = check_err(q, k, v, cfg, True)
            pr(f"| {bm}×{bn} | {ms:.3f} | {err:.3e} | {smem // 1024} KB |")
        except Exception as e:  # noqa: BLE001
            pr(f"| {bm}×{bn} | 失败（{type(e).__name__}） | - | {smem // 1024} KB |")
    pr("")

    # ================= 组 C：调度策略 × 序列长度 =================
    pr("### C. dynamic vs persistent × 序列长度（causal，BM=64 BN=64 stages=2 warps=4）")
    pr("")
    pr("| seq_len | dynamic ms | persistent ms | CTA 池 | PyTorch SDPA ms | 最大误差 |")
    pr("|---|---|---|---|---|---|")
    for seq in (512, 1000, 1024, 2048, 4096, 8192):
        wl = Workload(batch=4, heads=32, seq_len=seq, head_dim=64, causal=True)
        qkv = wl.make_qkv()
        q, k, v = qkv["q"], qkv["k"], qkv["v"]
        cfg_d = PipelineConfig(block_m=64, block_n=64, block_d=64,
                               num_stages=2, num_warps=4, schedule="dynamic")
        cfg_p = PipelineConfig(block_m=64, block_n=64, block_d=64,
                               num_stages=2, num_warps=4, schedule="persistent")
        cfg_p.num_ctas = persistent_ctas(cfg_p, wl, gpu, cmodel)
        ms_d = bench_min(lambda: run_attention(q, k, v, cfg_d, causal=True)[2])
        ms_p = bench_min(lambda: run_attention(q, k, v, cfg_p, causal=True)[2])
        ms_t = sdpa_ms(q, k, v, True)
        err = check_err(q, k, v, cfg_d, True)
        pr(f"| {seq} | {ms_d:.3f} | {ms_p:.3f} | {cfg_p.num_ctas} | {ms_t:.3f} | {err:.3e} |")
    pr("")

    # ================= 写入结果文件 =================
    if not args.no_append:
        out = args.out or (PROJECT_ROOT / "docs" / "reports" / "async_pipeline" / "results12-13.txt")
        with open(out, "a", encoding="utf-8") as f:
            f.write("\n" + "\n".join(lines) + "\n")
        print(f"已追加写入 {out}")
    return 0


def parse_args(argv=None):
    p = argparse.ArgumentParser(description="创新点2 对照实验")
    p.add_argument("--no-append", action="store_true", help="只打印，不写入结果文件")
    p.add_argument("--out", type=Path, default=None, help="结果文件路径（默认 docs/reports/async_pipeline/results12-13.txt）")
    return p.parse_args(argv)


if __name__ == "__main__":
    sys.exit(main())
