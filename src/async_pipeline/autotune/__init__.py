"""自动调优：对代价模型 top-K 候选做实测计时，选实测最快者（可选开关）。"""

from .tuner import tune_topk

__all__ = ["tune_topk"]
