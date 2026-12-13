"""负载形状（workload）定义：batch、头数、序列长度、头维度、因果掩码、数据类型。

创新点2 的联合配置选择以负载形状为输入：
块大小、流水深度、调度策略都随 seq_len / head_dim / causal 变化。
"""

from dataclasses import dataclass
from typing import Any, Dict

import torch


@dataclass
class Workload:
    batch: int = 4
    heads: int = 32
    seq_len: int = 2048
    head_dim: int = 64
    causal: bool = True
    dtype: str = "float16"

    # ---- 派生量 ----
    @property
    def batch_heads(self) -> int:
        return self.batch * self.heads

    @property
    def torch_dtype(self) -> torch.dtype:
        return getattr(torch, self.dtype)

    @property
    def flops(self) -> float:
        """总有效 FLOPs（含 QK^T 与 PV 两个 GEMM，各 2*N^2*d，causal 约减半）。"""
        f = 4.0 * self.batch_heads * (self.seq_len ** 2) * self.head_dim
        return f * 0.5 if self.causal else f

    @classmethod
    def from_dict(cls, d: Dict[str, Any]) -> "Workload":
        fields = {k: v for k, v in d.items() if k in cls.__dataclass_fields__}
        return cls(**fields)

    def to_dict(self) -> Dict[str, Any]:
        return {
            "batch": self.batch,
            "heads": self.heads,
            "seq_len": self.seq_len,
            "head_dim": self.head_dim,
            "causal": self.causal,
            "dtype": self.dtype,
        }

    def make_qkv(self, seed: int = 0) -> Dict[str, torch.Tensor]:
        """构造 Q/K/V 测试张量（固定种子，保证可复现），shape 均为 [batch, heads, seq, dim]。"""
        gen = torch.Generator(device="cuda").manual_seed(seed)
        shape = (self.batch, self.heads, self.seq_len, self.head_dim)
        return {
            "q": torch.randn(shape, device="cuda", dtype=self.torch_dtype, generator=gen),
            "k": torch.randn(shape, device="cuda", dtype=self.torch_dtype, generator=gen),
            "v": torch.randn(shape, device="cuda", dtype=self.torch_dtype, generator=gen),
        }
