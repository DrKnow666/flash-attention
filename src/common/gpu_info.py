"""GPU 硬件信息：用 torch 实测当前设备属性，再与 configs/gpu_profiles/ 下的 YAML 合并。

YAML 配置可补充 torch 拿不到的常量（如 SMEM 上限、HBM 带宽、峰值算力）；
合并顺序：内置默认值 <- YAML 配置文件 <- torch 实测值（实测优先，换机器不写死）。
"""

from pathlib import Path
from typing import Any, Dict, Optional

import torch

from .config_loader import deep_merge, load_yaml

# RTX 4090 (Ada, sm_89) 的公开规格，作为兜底默认值
DEFAULT_PROFILE = {
    "name": "unknown",
    "compute_capability": "8.9",
    "sm_count": 128,
    "smem_per_sm_bytes": 102400,      # 每 SM 可用共享内存（4090 为 100 KiB）
    "max_threads_per_sm": 1536,
    "warp_size": 32,
    "hbm_gbps": 1008.0,
    "fp16_tflops": 165.0,             # 稠密 FP16 峰值（无稀疏加速）
    "l2_mb": 72,
}


def _torch_properties() -> Dict[str, Any]:
    if not torch.cuda.is_available():
        return {}
    p = torch.cuda.get_device_properties(0)
    return {
        "name": p.name,
        "compute_capability": f"{p.major}.{p.minor}",
        "sm_count": p.multi_processor_count,
        "max_threads_per_sm": p.max_threads_per_multi_processor,
        "total_memory_gb": round(p.total_memory / 2**30, 1),
    }


def detect_gpu_profile(
    profile_path: Optional[Path] = None,
    gpu_profiles_dir: Optional[Path] = None,
) -> Dict[str, Any]:
    """返回当前 GPU 的硬件参数字典。

    profile_path：显式指定的 YAML；gpu_profiles_dir：目录下按实测 GPU 名称
    自动匹配（如 nvidia_geforce_rtx_4090.yaml）。
    """
    path = profile_path
    if path is None and gpu_profiles_dir is not None:
        props = _torch_properties()
        name = props.get("name", "").lower().replace(" ", "_").replace("nvidia_", "")
        candidate = Path(gpu_profiles_dir) / f"{name}.yaml"
        if candidate.is_file():
            path = candidate

    profile = dict(DEFAULT_PROFILE)
    if path is not None and Path(path).is_file():
        profile = deep_merge(profile, load_yaml(Path(path)))
    profile = deep_merge(profile, _torch_properties())
    return profile
