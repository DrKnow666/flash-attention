"""创新点2 核心：Triton 注意力前向内核，分块 + 流水 + 调度联合可调。

设计要点（对应论文 Algorithm 1 与创新点2 的做法）：
  1. 分块（tiling）：Q 按 BLOCK_M、K/V 按 BLOCK_N 切块，全程不物化 N×N 注意力矩阵；
  2. 流水（pipelining）：K/V 块循环使用 tl.range(num_stages=NUM_STAGES) 软件流水，
     底层在 sm_89（Ada）上自动生成 cp.async 异步拷贝，使 HBM→SRAM 加载与
     GEMM / Online Softmax / PV 累加重叠执行；
  3. 调度（scheduling）：
     - dynamic：每个 Q 块一个 CTA，由硬件 grid 调度（简单直接）；
     - persistent：固定 NUM_CTAS 个 CTA 循环取 Q 块——causal 负载下越靠后的
       Q 块需要扫描的 K 块越少，先完成的 CTA 自动领取剩余块，消除尾部 SM 空转；
  4. Online Softmax：逐块维护运行最大值 m 与归一化因子 l，新块到达时按
     缩放因子重缩放已累积结果（与论文 Algorithm 1 第 10-12 行一致）。

注意：首次调用包含 Triton JIT 编译（秒级），attention_forward 会先做一次
不计时的编译/预热调用，之后计时才是纯 kernel 时间。
"""

import torch
import triton
import triton.language as tl


@triton.jit
def _attn_core(
    Q, K, V, O, LSE,
    pid_m, sm_scale,
    stride_qb, stride_qh, stride_qm,
    stride_kb, stride_kh, stride_kn,
    stride_vb, stride_vh, stride_vn,
    stride_ob, stride_oh, stride_om,
    bh, N_CTX: tl.constexpr,
    NUM_HEADS: tl.constexpr,
    BLOCK_M: tl.constexpr, BLOCK_N: tl.constexpr, BLOCK_D: tl.constexpr,
    NUM_STAGES: tl.constexpr, CAUSAL: tl.constexpr,
):
    """一个 Q 块（pid_m）的全部计算：Q 常驻寄存器，K/V 块流式流水加载。"""
    b = bh // NUM_HEADS
    h = bh % NUM_HEADS

    offs_m = pid_m * BLOCK_M + tl.arange(0, BLOCK_M)
    offs_d = tl.arange(0, BLOCK_D)
    mask_m = offs_m < N_CTX

    q_ptr = Q + b * stride_qb + h * stride_qh + offs_m[:, None] * stride_qm + offs_d[None, :]
    q = tl.load(q_ptr, mask=mask_m[:, None], other=0.0)
    # 标量乘法会提升为 fp32，先乘（fp32 精度）再转回 fp16，保证 dot 两侧同为 fp16
    q = (q * sm_scale).to(tl.float16)

    m_i = tl.full([BLOCK_M], float("-inf"), tl.float32)
    l_i = tl.zeros([BLOCK_M], tl.float32)
    acc = tl.zeros([BLOCK_M, BLOCK_D], tl.float32)

    # causal：K 块只扫到本 Q 块的列尾（对角含在内）；非 causal：扫全部 K 块
    # 注意上界按 Q 块列尾 (pid_m+1)*BLOCK_M 计算——当 BLOCK_M > BLOCK_N 时，
    # 每个 Q 块需要扫过多个 K 块，不能按 pid_m*BLOCK_N 截断。
    if CAUSAL:
        k_hi = tl.minimum((pid_m + 1) * BLOCK_M, N_CTX)
    else:
        k_hi = N_CTX

    # ---- K/V 块主循环：NUM_STAGES 级软件流水，加载与计算重叠 ----
    for start_n in tl.range(0, k_hi, BLOCK_N, num_stages=NUM_STAGES):
        offs_n = start_n + tl.arange(0, BLOCK_N)
        mask_n = offs_n < N_CTX

        k_ptr = K + b * stride_kb + h * stride_kh + offs_n[:, None] * stride_kn + offs_d[None, :]
        k = tl.load(k_ptr, mask=mask_n[:, None], other=0.0)

        qk = tl.dot(q, tl.trans(k))  # [BLOCK_M, BLOCK_N]，fp16 输入、fp32 累加

        if CAUSAL:
            qk = tl.where(offs_m[:, None] >= offs_n[None, :], qk, float("-inf"))

        # ---- Online Softmax：块内统计量与历史结果按缩放因子合并 ----
        m_ij = tl.maximum(m_i, tl.max(qk, 1))
        p = tl.exp(qk - m_ij[:, None])
        l_ij = tl.sum(p, 1)
        alpha = tl.exp(m_i - m_ij)
        l_i = l_i * alpha + l_ij
        acc = acc * alpha[:, None]

        v_ptr = V + b * stride_vb + h * stride_vh + offs_n[:, None] * stride_vn + offs_d[None, :]
        v = tl.load(v_ptr, mask=mask_n[:, None], other=0.0)
        acc = tl.dot(p.to(v.dtype), v, acc)

        m_i = m_ij

    # ---- 写回：O 与 log-sum-exp ----
    o = acc / l_i[:, None]
    o_ptr = O + b * stride_ob + h * stride_oh + offs_m[:, None] * stride_om + offs_d[None, :]
    tl.store(o_ptr, o.to(O.dtype.element_ty), mask=mask_m[:, None])

    lse = m_i + tl.log(l_i)
    tl.store(LSE + bh * N_CTX + offs_m, lse, mask=mask_m)


@triton.jit
def _attn_fwd_kernel(
    Q, K, V, O, LSE,
    sm_scale,
    stride_qb, stride_qh, stride_qm,
    stride_kb, stride_kh, stride_kn,
    stride_vb, stride_vh, stride_vn,
    stride_ob, stride_oh, stride_om,
    N_CTX: tl.constexpr, NUM_HEADS: tl.constexpr,
    BLOCK_M: tl.constexpr, BLOCK_N: tl.constexpr, BLOCK_D: tl.constexpr,
    NUM_STAGES: tl.constexpr, CAUSAL: tl.constexpr,
    PERSISTENT: tl.constexpr, NUM_TILES: tl.constexpr, NUM_CTAS: tl.constexpr,
):
    pid = tl.program_id(0)
    bh = tl.program_id(1)

    if PERSISTENT:
        # 固定 CTA 池循环取 Q 块：先完成的 CTA 自动领取剩余块，尾部负载均衡
        for tile in tl.range(pid, NUM_TILES, NUM_CTAS):
            _attn_core(Q, K, V, O, LSE, tile, sm_scale,
                       stride_qb, stride_qh, stride_qm,
                       stride_kb, stride_kh, stride_kn,
                       stride_vb, stride_vh, stride_vn,
                       stride_ob, stride_oh, stride_om,
                       bh, N_CTX, NUM_HEADS, BLOCK_M, BLOCK_N, BLOCK_D,
                       NUM_STAGES, CAUSAL)
    else:
        # 每个 Q 块一个 CTA，由硬件 grid 调度
        _attn_core(Q, K, V, O, LSE, pid, sm_scale,
                   stride_qb, stride_qh, stride_qm,
                   stride_kb, stride_kh, stride_kn,
                   stride_vb, stride_vh, stride_vn,
                   stride_ob, stride_oh, stride_om,
                   bh, N_CTX, NUM_HEADS, BLOCK_M, BLOCK_N, BLOCK_D,
                   NUM_STAGES, CAUSAL)


def _cdiv(a: int, b: int) -> int:
    return (a + b - 1) // b


# 已编译配置缓存：首次调用做一次不计时的编译+预热
_compiled_cache = set()


def attention_forward(q, k, v, cfg, sm_scale=None, causal=None):
    """按联合配置 cfg（PipelineConfig 同名字段）运行内核，返回 (o, lse, elapsed_ms)。

    cfg 需要字段：block_m, block_n, block_d, num_stages, num_warps,
    schedule ('dynamic'/'persistent'), num_ctas（persistent 时的 CTA 数）。
    """
    B, H, N, D = q.shape
    assert k.shape == v.shape == q.shape, "Q/K/V 形状必须一致 [B, H, N, D]"
    assert D == cfg.block_d, f"head_dim({D}) 必须等于 BLOCK_D({cfg.block_d})"
    assert q.is_cuda and q.is_contiguous() and k.is_contiguous() and v.is_contiguous()

    if sm_scale is None:
        sm_scale = 1.0 / (D ** 0.5)
    if causal is None:
        causal = True

    o = torch.empty_like(q)
    lse = torch.empty((B * H, N), device=q.device, dtype=torch.float32)

    num_tiles = _cdiv(N, cfg.block_m)

    persistent = cfg.schedule == "persistent"
    if persistent:
        n_ctas = cfg.num_ctas if cfg.num_ctas else num_tiles
        grid = (min(n_ctas, num_tiles), B * H)
    else:
        n_ctas = num_tiles
        grid = (num_tiles, B * H)

    def _launch():
        _attn_fwd_kernel[grid](
            q, k, v, o, lse,
            sm_scale,
            q.stride(0), q.stride(1), q.stride(2),
            k.stride(0), k.stride(1), k.stride(2),
            v.stride(0), v.stride(1), v.stride(2),
            o.stride(0), o.stride(1), o.stride(2),
            N_CTX=N, NUM_HEADS=H,
            BLOCK_M=cfg.block_m, BLOCK_N=cfg.block_n, BLOCK_D=cfg.block_d,
            NUM_STAGES=cfg.num_stages, CAUSAL=causal,
            PERSISTENT=persistent, NUM_TILES=num_tiles, NUM_CTAS=n_ctas,
            num_warps=cfg.num_warps,
            num_stages=cfg.num_stages,
        )

    cache_key = (
        B, H, N, D, str(q.dtype), cfg.block_m, cfg.block_n, cfg.block_d,
        cfg.num_stages, cfg.num_warps, cfg.schedule, cfg.num_ctas, bool(causal),
    )
    if cache_key not in _compiled_cache:
        _launch()  # 触发 JIT 编译并预热，不计时
        torch.cuda.synchronize()
        _compiled_cache.add(cache_key)

    start = torch.cuda.Event(enable_timing=True)
    end = torch.cuda.Event(enable_timing=True)
    start.record()
    _launch()
    end.record()
    torch.cuda.synchronize()
    elapsed_ms = start.elapsed_time(end)
    return o, lse, elapsed_ms
