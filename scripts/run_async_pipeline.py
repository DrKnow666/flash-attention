#!/usr/bin/env python3
"""创新点2（分块—流水协同的异步调度）直接运行入口。

流程：探测 GPU → 读负载形状 → 启发式剪枝 + 代价模型排序（可选 autotune 实测）
     → 输出联合配置 → 运行 Triton 内核 → 与 PyTorch 参考实现对比。

用法：
    venv/bin/python scripts/run_async_pipeline.py                    # 默认负载
    venv/bin/python scripts/run_async_pipeline.py --seq-len 4096 --heads 16
    venv/bin/python scripts/run_async_pipeline.py --workload configs/workloads/default.yaml
    venv/bin/python scripts/run_async_pipeline.py --autotune          # 对 top-K 实测微调
    venv/bin/python scripts/run_async_pipeline.py --list-candidates   # 查看 top-5 候选
    venv/bin/python scripts/run_async_pipeline.py --no-check          # 跳过正确性对比
"""

import argparse
import os
import sys
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(PROJECT_ROOT))


def _setup_cpath() -> None:
    """服务器无 sudo，Python 头文件解包在 tools/python3.12-headers/。

    Triton 运行时要用 gcc 把 cuda_utils 桥接代码编译成 .so（需要 Python.h），
    此处按 venv 位置自动定位头文件并设置 CPATH（C 编译器头文件搜索路径），
    保证"直接运行"无需手动设置环境变量。
    """
    try:
        tools = Path(sys.executable).resolve().parents[2]  # .../tools/venv/bin/python -> tools
        hdr = tools / "python3.12-headers" / "usr" / "include"
        if (hdr / "python3.12" / "Python.h").is_file():
            os.environ.setdefault("CPATH", f"{hdr}:{hdr / 'python3.12'}")
    except Exception:
        pass  # 非目标服务器环境：交给系统自带头文件


_setup_cpath()

import torch  # noqa: E402

from src.common import Workload, detect_gpu_profile, load_yaml  # noqa: E402
from src.async_pipeline import JointSelector, run_attention  # noqa: E402


def parse_args(argv=None):
    p = argparse.ArgumentParser(description="创新点2：分块—流水协同的异步调度")
    p.add_argument("--workload", type=Path, default=None, help="负载形状 YAML（默认 configs/workloads/default.yaml）")
    p.add_argument("--gpu-profile", type=Path, default=None, help="GPU 参数 YAML（默认按实测 GPU 自动匹配）")
    p.add_argument("--batch", type=int, default=None)
    p.add_argument("--heads", type=int, default=None)
    p.add_argument("--seq-len", type=int, default=None)
    p.add_argument("--head-dim", type=int, default=None)
    p.add_argument("--no-causal", action="store_true", help="去掉因果掩码")
    p.add_argument("--dtype", type=str, default=None, choices=["float16", "bfloat16", "float32"])
    p.add_argument("--autotune", action="store_true", help="对代价模型 top-K 候选做实测微调")
    p.add_argument("--schedule", type=str, default=None, choices=["dynamic", "persistent"],
                   help="只在该调度策略内选择（用于对比两种调度）")
    p.add_argument("--no-check", action="store_true", help="跳过与 PyTorch 参考实现的对比")
    p.add_argument("--list-candidates", action="store_true", help="打印代价模型 top-5 候选后退出")
    p.add_argument("--seed", type=int, default=0)
    return p.parse_args(argv)


def load_rules(kind: str) -> dict:
    d = PROJECT_ROOT / "configs" / "rules" / "async_pipeline" / kind / "default.yaml"
    return load_yaml(d) if d.is_file() else {}


def main(argv=None):
    args = parse_args(argv)

    # ---- 1. GPU 硬件参数 ----
    gpu = detect_gpu_profile(
        profile_path=args.gpu_profile,
        gpu_profiles_dir=PROJECT_ROOT / "configs" / "gpu_profiles",
    )
    print(f"[1] GPU: {gpu['name']}  sm{gpu['compute_capability']}  "
          f"{gpu['sm_count']} SM  {gpu['hbm_gbps']} GB/s  {gpu['fp16_tflops']} TFLOPS(fp16)")

    # ---- 2. 负载形状 ----
    wl_path = args.workload or (PROJECT_ROOT / "configs" / "workloads" / "default.yaml")
    workload = Workload.from_dict(load_yaml(wl_path) if wl_path.is_file() else {})
    overrides = {
        "batch": args.batch, "heads": args.heads, "seq_len": args.seq_len,
        "head_dim": args.head_dim, "dtype": args.dtype,
    }
    for k, v in overrides.items():
        if v is not None:
            setattr(workload, k, v)
    if args.no_causal:
        workload.causal = False
    print(f"[2] 负载: batch={workload.batch} heads={workload.heads} "
          f"seq_len={workload.seq_len} head_dim={workload.head_dim} "
          f"causal={workload.causal} dtype={workload.dtype}")

    # ---- 3. 联合选择器 ----
    selector = JointSelector(
        gpu=gpu,
        search_space=load_rules("search_space"),
        hparams=load_rules("heuristics"),
        cmodel_params=load_rules("cost_model"),
    )
    cands = selector.candidates(workload)
    print(f"[3] 启发式剪枝后候选数: {len(cands)}")

    qkv = None
    if args.autotune:
        qkv = workload.make_qkv(seed=args.seed)

    result = selector.select(workload, use_autotune=args.autotune, qkv=qkv,
                             schedule=args.schedule)

    if args.list_candidates:
        print("\n代价模型 top-5 候选（联合配置, 预估时延 ms）:")
        for cfg, est in result.ranking[:5]:
            print(f"  {cfg.describe():<70} {est}")
        return 0

    print("[4] " + result.summary())

    # ---- 4. 运行内核 ----
    if qkv is None:
        qkv = workload.make_qkv(seed=args.seed)
    q, k, v = qkv["q"], qkv["k"], qkv["v"]
    out, _lse, ms = run_attention(q, k, v, result.cfg, causal=workload.causal)
    print(f"[5] 内核运行: {ms:.3f} ms   （代价模型预估 {result.metrics.get('est_ms')} ms）")

    # ---- 5. 与 PyTorch 参考实现对比 ----
    if not args.no_check:
        ref = torch.nn.functional.scaled_dot_product_attention(
            q, k, v, is_causal=workload.causal)
        err = (out - ref).abs().max().item()
        print(f"[6] 与 PyTorch SDPA 对比: max|diff| = {err:.3e}   "
              f"{'通过' if err < 0.05 else '偏大，请检查'}（fp16 正常量级 < 0.05）")
    return 0


if __name__ == "__main__":
    sys.exit(main())
