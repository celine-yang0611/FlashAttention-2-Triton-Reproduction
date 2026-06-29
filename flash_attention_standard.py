import torch
import triton
import triton.language as tl
import pytest

# 尝试导入官方 Flash-Attn 2
try:
    from flash_attn import flash_attn_func
    HAS_FLASH = True
except ImportError:
    HAS_FLASH = False

DEVICE = triton.runtime.driver.active.get_active_torch_device()
TORCH_HAS_FP8 = hasattr(torch, 'float8_e5m2')

# --- 1. Forward Kernel (保持 Autotune 以兼顾灵活性) ---
@triton.autotune(
    configs=[triton.Config({'BLOCK_M': 128, 'BLOCK_N': 64}, num_stages=4, num_warps=8)],
    key=['N_CTX', 'HEAD_DIM'],
)
@triton.jit
def _attn_fwd_kernel(
    Q, K, V, sm_scale, L, Out,
    stride_qz, stride_qh, stride_qm, stride_qk,
    stride_kz, stride_kh, stride_kn, stride_kk,
    stride_vz, stride_vh, stride_vn, stride_vk,
    stride_oz, stride_oh, stride_om, stride_ok,
    Z, H, N_CTX,
    HEAD_DIM: tl.constexpr, BLOCK_M: tl.constexpr, BLOCK_N: tl.constexpr, STAGE: tl.constexpr
):
    start_m = tl.program_id(0)
    off_hz = tl.program_id(1)
    off_z, off_h = off_hz // H, off_hz % H
    
    q_ptr = Q + off_z * stride_qz + off_h * stride_qh
    k_ptr = K + off_z * stride_kz + off_h * stride_kh
    v_ptr = V + off_z * stride_vz + off_h * stride_vh
    o_ptr = Out + off_z * stride_oz + off_h * stride_oh
    
    offs_m = start_m * BLOCK_M + tl.arange(0, BLOCK_M)
    offs_n = tl.arange(0, BLOCK_N)
    offs_k = tl.arange(0, HEAD_DIM)
    
    q = tl.load(q_ptr + (offs_m[:, None] * stride_qm + offs_k[None, :] * stride_qk), mask=offs_m[:, None] < N_CTX)
    m_i = tl.zeros([BLOCK_M], dtype=tl.float32) - float("inf")
    l_i = tl.zeros([BLOCK_M], dtype=tl.float32) + 1.0
    acc = tl.zeros([BLOCK_M, HEAD_DIM], dtype=tl.float32)
    
    qk_scale = sm_scale * 1.44269504 # log2(e)
    hi = N_CTX if STAGE != 3 else tl.minimum((start_m + 1) * BLOCK_M, N_CTX)

    for start_n in range(0, hi, BLOCK_N):
        k = tl.load(k_ptr + ( (start_n + offs_n)[:, None] * stride_kn + offs_k[None, :] * stride_kk), mask=(start_n + offs_n[:, None]) < N_CTX)
        v = tl.load(v_ptr + ( (start_n + offs_n)[:, None] * stride_vn + offs_k[None, :] * stride_vk), mask=(start_n + offs_n[:, None]) < N_CTX)
        qk = tl.dot(q.to(tl.float16), tl.trans(k.to(tl.float16))) * qk_scale
        if STAGE == 3:
            qk = tl.where(offs_m[:, None] >= (start_n + offs_n[None, :]), qk, -1.0e6)
        m_ij = tl.maximum(m_i, tl.max(qk, 1))
        p = tl.math.exp2(qk - m_ij[:, None])
        l_ij = tl.sum(p, 1)
        alpha = tl.math.exp2(m_i - m_ij)
        acc = acc * alpha[:, None]
        acc += tl.dot(p.to(tl.float16), v.to(tl.float16))
        l_i = l_i * alpha + l_ij
        m_i = m_ij

    acc = acc / l_i[:, None]
    tl.store(L + off_hz * N_CTX + offs_m, m_i + tl.math.log2(l_i), mask=offs_m < N_CTX)
    tl.store(o_ptr + (offs_m[:, None] * stride_om + offs_k[None, :] * stride_ok), acc.to(Out.dtype.element_ty), mask=offs_m[:, None] < N_CTX)

# --- 2. Backward Kernel 1: dK & dV (BLOCK_M=32, BLOCK_N=128) ---
@triton.jit
def _attn_bwd_dkdv_kernel(
    Q, K, V, sm_scale, DO, DK, DV, L, D,
    stride_qz, stride_qh, stride_qm, stride_qk,
    stride_kz, stride_kh, stride_kn, stride_kk,
    stride_vz, stride_vh, stride_vn, stride_vk,
    Z, H, N_CTX, HEAD_DIM: tl.constexpr, 
    BLOCK_M: tl.constexpr, # 32
    BLOCK_N: tl.constexpr, # 128
    CAUSAL: tl.constexpr
):
    off_hz = tl.program_id(0)
    start_n = tl.program_id(1) * BLOCK_N
    off_z, off_h = off_hz // H, off_hz % H
    
    offs_n = start_n + tl.arange(0, BLOCK_N)
    offs_k = tl.arange(0, HEAD_DIM)
    mask_n = offs_n < N_CTX
    
    k = tl.load(K + off_z * stride_kz + off_h * stride_kh + offs_n[:, None] * stride_kn + offs_k[None, :] * stride_kk, mask=mask_n[:, None]).to(tl.float16)
    v = tl.load(V + off_z * stride_vz + off_h * stride_vh + offs_n[:, None] * stride_vn + offs_k[None, :] * stride_vk, mask=mask_n[:, None]).to(tl.float16)
    
    dv = tl.zeros([BLOCK_N, HEAD_DIM], dtype=tl.float32)
    dk = tl.zeros([BLOCK_N, HEAD_DIM], dtype=tl.float32)
    qk_scale = sm_scale * 1.44269504

    for start_m in range(start_n if CAUSAL else 0, N_CTX, BLOCK_M):
        offs_m = start_m + tl.arange(0, BLOCK_M)
        mask_m = offs_m < N_CTX
        q = tl.load(Q + off_z * stride_qz + off_h * stride_qh + offs_m[:, None] * stride_qm + offs_k[None, :] * stride_qk, mask=mask_m[:, None]).to(tl.float16)
        do = tl.load(DO + off_z * stride_qz + off_h * stride_qh + offs_m[:, None] * stride_qm + offs_k[None, :] * stride_qk, mask=mask_m[:, None]).to(tl.float16)
        l_i = tl.load(L + off_hz * N_CTX + offs_m, mask=mask_m)
        di = tl.load(D + off_hz * N_CTX + offs_m, mask=mask_m)
        
        p = tl.math.exp2(tl.dot(q, tl.trans(k)) * qk_scale - l_i[:, None])
        if CAUSAL: p = tl.where(offs_m[:, None] >= offs_n[None, :], p, 0.0)
        dv += tl.dot(tl.trans(p.to(tl.float16)), do)
        ds = p * (tl.dot(do, tl.trans(v)) - di[:, None])
        dk += tl.dot(tl.trans(ds.to(tl.float16)), q)

    tl.store(DV + off_z * stride_vz + off_h * stride_vh + offs_n[:, None] * stride_vn + offs_k[None, :] * stride_vk, dv, mask=mask_n[:, None])
    tl.store(DK + off_z * stride_kz + off_h * stride_kh + offs_n[:, None] * stride_kn + offs_k[None, :] * stride_kk, (dk * qk_scale).to(DK.dtype.element_ty), mask=mask_n[:, None])

# --- 3. Backward Kernel 2: dQ (BLOCK_M=128, BLOCK_N=32) ---
@triton.jit
def _attn_bwd_dq_kernel(
    Q, K, V, sm_scale, DO, DQ, L, D,
    stride_qz, stride_qh, stride_qm, stride_qk,
    stride_kz, stride_kh, stride_kn, stride_kk,
    stride_vz, stride_vh, stride_vn, stride_vk,
    Z, H, N_CTX, HEAD_DIM: tl.constexpr, 
    BLOCK_M: tl.constexpr, # 128
    BLOCK_N: tl.constexpr, # 32
    CAUSAL: tl.constexpr
):
    off_hz = tl.program_id(0)
    start_m = tl.program_id(1) * BLOCK_M
    off_z, off_h = off_hz // H, off_hz % H
    offs_m = start_m + tl.arange(0, BLOCK_M)
    offs_k = tl.arange(0, HEAD_DIM)
    mask_m = offs_m < N_CTX
    
    q = tl.load(Q + off_z * stride_qz + off_h * stride_qh + offs_m[:, None] * stride_qm + offs_k[None, :] * stride_qk, mask=mask_m[:, None]).to(tl.float16)
    do = tl.load(DO + off_z * stride_qz + off_h * stride_qh + offs_m[:, None] * stride_qm + offs_k[None, :] * stride_qk, mask=mask_m[:, None]).to(tl.float16)
    l_i, di = tl.load(L + off_hz * N_CTX + offs_m, mask=mask_m), tl.load(D + off_hz * N_CTX + offs_m, mask=mask_m)
    dq = tl.zeros([BLOCK_M, HEAD_DIM], dtype=tl.float32)
    qk_scale = sm_scale * 1.44269504

    for start_n in range(0, start_m + BLOCK_M if CAUSAL else N_CTX, BLOCK_N):
        offs_n = start_n + tl.arange(0, BLOCK_N)
        mask_n = offs_n < N_CTX
        k = tl.load(K + off_z * stride_kz + off_h * stride_kh + offs_n[:, None] * stride_kn + offs_k[None, :] * stride_kk, mask=mask_n[:, None]).to(tl.float16)
        v = tl.load(V + off_z * stride_vz + off_h * stride_vh + offs_n[:, None] * stride_vn + offs_k[None, :] * stride_vk, mask=mask_n[:, None]).to(tl.float16)
        p = tl.math.exp2(tl.dot(q, tl.trans(k)) * qk_scale - l_i[:, None])
        if CAUSAL: p = tl.where(offs_m[:, None] >= offs_n[None, :], p, 0.0)
        ds = p * (tl.dot(do, tl.trans(v)) - di[:, None])
        dq += tl.dot(ds.to(tl.float16), k)
    tl.store(DQ + off_z * stride_qz + off_h * stride_qh + offs_m[:, None] * stride_qm + offs_k[None, :] * stride_qk, (dq * qk_scale).to(DQ.dtype.element_ty), mask=mask_m[:, None])

# --- 4. Python Interface ---
class _attention(torch.autograd.Function):
    @staticmethod
    def forward(ctx, q, k, v, causal, sm_scale):
        o = torch.empty_like(q, dtype=torch.float16 if q.dtype == torch.float8_e5m2 else q.dtype)
        L = torch.empty((q.shape[0] * q.shape[1], q.shape[2]), device=q.device, dtype=torch.float32)
        grid = lambda META: (triton.cdiv(q.shape[2], META['BLOCK_M']), q.shape[0] * q.shape[1])
        _attn_fwd_kernel[grid](
            q, k, v, sm_scale, L, o, q.stride(0), q.stride(1), q.stride(2), q.stride(3),
            k.stride(0), k.stride(1), k.stride(2), k.stride(3), v.stride(0), v.stride(1), v.stride(2), v.stride(3),
            o.stride(0), o.stride(1), o.stride(2), o.stride(3), q.shape[0], q.shape[1], q.shape[2],
            HEAD_DIM=q.shape[-1], STAGE=3 if causal else 1
        )
        ctx.save_for_backward(q, k, v, o, L)
        ctx.sm_scale, ctx.causal, ctx.o_stride = sm_scale, causal, o.stride()
        return o

    @staticmethod
    def backward(ctx, do):
        q, k, v, o, L = ctx.saved_tensors
        dq, dk, dv = torch.zeros_like(q, dtype=torch.float16), torch.zeros_like(k, dtype=torch.float16), torch.zeros_like(v, dtype=torch.float16)
        delta = torch.empty_like(L)
        Z, H, N_CTX = q.shape[0], q.shape[1], q.shape[2]
        
        # Preprocess
        grid_prep = (triton.cdiv(N_CTX, 128), Z * H)
        _attn_bwd_preprocess[grid_prep](o, do, delta, Z, H, N_CTX, o.stride(0), o.stride(1), o.stride(2), o.stride(3), 128, q.shape[-1])
        
        # dK, dV: BLOCK_M=32, BLOCK_N=128
        grid_dkdv = (Z * H, triton.cdiv(N_CTX, 128))
        _attn_bwd_dkdv_kernel[grid_dkdv](
            q, k, v, ctx.sm_scale, do, dk, dv, L, delta,
            q.stride(0), q.stride(1), q.stride(2), q.stride(3),
            k.stride(0), k.stride(1), k.stride(2), k.stride(3),
            v.stride(0), v.stride(1), v.stride(2), v.stride(3),
            Z, H, N_CTX, q.shape[-1], 32, 128, ctx.causal
        )
        
        # dQ: BLOCK_M=128, BLOCK_N=32
        grid_dq = (Z * H, triton.cdiv(N_CTX, 128))
        _attn_bwd_dq_kernel[grid_dq](
            q, k, v, ctx.sm_scale, do, dq, L, delta,
            q.stride(0), q.stride(1), q.stride(2), q.stride(3),
            k.stride(0), k.stride(1), k.stride(2), k.stride(3),
            v.stride(0), v.stride(1), v.stride(2), v.stride(3),
            Z, H, N_CTX, q.shape[-1], 128, 32, ctx.causal
        )
        return dq, dk, dv, None, None

attention = _attention.apply

@triton.jit
def _attn_bwd_preprocess(O, DO, Delta, Z, H, N_CTX, stride_oz, stride_oh, stride_om, stride_ok, BLOCK_M: tl.constexpr, HEAD_DIM: tl.constexpr):
    off_m = tl.program_id(0) * BLOCK_M + tl.arange(0, BLOCK_M)
    off_hz = tl.program_id(1)
    off_z, off_h = off_hz // H, off_hz % H
    o = tl.load(O + off_z * stride_oz + off_h * stride_oh + off_m[:, None] * stride_om + tl.arange(0, HEAD_DIM)[None, :] * stride_ok, mask=off_m[:, None] < N_CTX)
    do = tl.load(DO + off_z * stride_oz + off_h * stride_oh + off_m[:, None] * stride_om + tl.arange(0, HEAD_DIM)[None, :] * stride_ok, mask=off_m[:, None] < N_CTX).to(tl.float32)
    delta = tl.sum(o * do, axis=1)
    tl.store(Delta + off_hz * N_CTX + off_m, delta, mask=off_m < N_CTX)

# --- 5. Benchmark ---
@triton.testing.perf_report([
    triton.testing.Benchmark(
        x_names=["N_CTX"], x_vals=[1024 * i for i in [1, 2, 4, 8]],
        line_arg="provider", line_vals=["triton-fp16", "flash", "triton-fp8"] if TORCH_HAS_FP8 else ["triton-fp16", "flash"],
        line_names=["Triton [FP16]", "Flash-2 [FP16]", "Triton [FP8]"], styles=[("blue", "-"), ("green", "-"), ("red", "--")],
        ylabel="TFLOPS", plot_name="official_comparison", 
        args={"H": 12, "BATCH": 4, "HEAD_DIM": 64, "causal": True}
    )
])
def benchmark(BATCH, H, N_CTX, HEAD_DIM, causal, provider):
    q = torch.randn((BATCH, H, N_CTX, HEAD_DIM), device=DEVICE, dtype=torch.float16, requires_grad=True)
    k = torch.randn((BATCH, H, N_CTX, HEAD_DIM), device=DEVICE, dtype=torch.float16)
    v = torch.randn((BATCH, H, N_CTX, HEAD_DIM), device=DEVICE, dtype=torch.float16)
    with torch.no_grad():
        out_tmp = attention(q, k, v, causal, 0.5)
        do = torch.randn_like(out_tmp)

    if provider == "flash":
        q_f = q.transpose(1, 2).detach().requires_grad_()
        k_f, v_f = k.transpose(1, 2), v.transpose(1, 2)
        fn = lambda: flash_attn_func(q_f, k_f, v_f, softmax_scale=0.5, causal=causal).backward(do.transpose(1, 2), retain_graph=True)
    elif provider == "triton-fp8":
        q8, k8, v8 = q.to(torch.float8_e5m2), k.to(torch.float8_e5m2), v.to(torch.float8_e5m2)
        fn = lambda: attention(q8, k8, v8, causal, 0.5).backward(do, retain_graph=True)
    else:
        fn = lambda: attention(q, k, v, causal, 0.5).backward(do, retain_graph=True)
    
    ms = triton.testing.do_bench(fn)
    # 官方标准算力公式: 4 * B * H * S^2 * D * 0.5(causal) * 2.5(bwd)
    total_flops = 4.0 * BATCH * H * N_CTX * N_CTX * HEAD_DIM * 0.5 * 2.5
    return total_flops / ms * 1e-9

if __name__ == "__main__":
    benchmark.run(save_path=".", print_data=True)