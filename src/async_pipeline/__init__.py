"""创新点2：分块—流水协同的异步调度。

在选定分块大小 (BLOCK_M, BLOCK_N) 后，联合选择：
  - 流水深度 num_stages（Triton 软件流水，底层 cp.async 异步拷贝重叠加载与计算）
  - warp 规模 num_warps
  - 调度策略 schedule（dynamic：每块一个 CTA / persistent：固定 CTA 循环取块，尾部负载均衡）
输出"分块参数 + 流水参数 + 调度策略"的联合配置，而不是只输出块大小。
"""

from .kernel import attention_forward
from .pipeline import PipelineConfig, run_attention
from .selectors.joint_selector import JointSelector, SelectionResult

__all__ = [
    "attention_forward",
    "PipelineConfig",
    "run_attention",
    "JointSelector",
    "SelectionResult",
]
