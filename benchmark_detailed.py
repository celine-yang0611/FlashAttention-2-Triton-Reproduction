import torch
import triton
import triton.language as tl
import pandas as pd

# 尝试导入官方 Flash-Attn 2
try:
    from flash_attn import flash_attn_func
    HAS_FLASH = True
except ImportError:
    HAS_FLASH = False

DEVICE = triton.runtime.driver.active.get_active_torch_device()

# --- 1. Forward Kernel ---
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
    
    qk_scale = sm_scale * 1.44269504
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

# --- 2. Backward Preprocess ---
@triton.jit
def _attn_bwd_preprocess(O, DO, Delta, Z, H, N_CTX, stride_oz, stride_oh, stride_om, stride_ok, BLOCK_M: tl.constexpr, HEAD_DIM: tl.constexpr):
    off_m = tl.program_id(0) * BLOCK_M + tl.arange(0, BLOCK_M)
    off_hz = tl.program_id(1)
    off_z, off_h = off_hz // H, off_hz % H
    o = tl.load(O + off_z * stride_oz + off_h * stride_oh + off_m[:, None] * stride_om + tl.arange(0, HEAD_DIM)[None, :] * stride_ok, mask=off_m[:, None] < N_CTX)
    do = tl.load(DO + off_z * stride_oz + off_h * stride_oh + off_m[:, None] * stride_om + tl.arange(0, HEAD_DIM)[None, :] * stride_ok, mask=off_m[:, None] < N_CTX).to(tl.float32)
    delta = tl.sum(o * do, axis=1)
    tl.store(Delta + off_hz * N_CTX + off_m, delta, mask=off_m < N_CTX)

# --- 3. Backward Kernel 1: dK & dV ---
@triton.jit
def _attn_bwd_dkdv_kernel(
    Q, K, V, sm_scale, DO, DK, DV, L, D,
    stride_qz, stride_qh, stride_qm, stride_qk,
    stride_kz, stride_kh, stride_kn, stride_kk,
    stride_vz, stride_vh, stride_vn, stride_vk,
    Z, H, N_CTX, HEAD_DIM: tl.constexpr, 
    BLOCK_M: tl.constexpr, BLOCK_N: tl.constexpr, CAUSAL: tl.constexpr
):
    off_hz = tl.program_id(0)
    start_n = tl.program_id(1) * BLOCK_N
    off_z, off_h = off_hz // H, off_hz % H
    offs_n, offs_k = start_n + tl.arange(0, BLOCK_N), tl.arange(0, HEAD_DIM)
    mask_n = offs_n < N_CTX
    
    k = tl.load(K + off_z * stride_kz + off_h * stride_kh + offs_n[:, None] * stride_kn + offs_k[None, :] * stride_kk, mask=mask_n[:, None]).to(tl.float16)
    v = tl.load(V + off_z * stride_vz + off_h * stride_vh + offs_n[:, None] * stride_vn + offs_k[None, :] * stride_vk, mask=mask_n[:, None]).to(tl.float16)
    dv, dk = tl.zeros([BLOCK_N, HEAD_DIM], dtype=tl.float32), tl.zeros([BLOCK_N, HEAD_DIM], dtype=tl.float32)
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

    tl.store(DV + off_z * stride_vz + off_h * stride_vh + offs_n[:, None] * stride_vn + offs_k[None, :], dv, mask=mask_n[:, None])
    tl.store(DK + off_z * stride_kz + off_h * stride_kh + offs_n[:, None] * stride_kn + offs_k[None, :], (dk * qk_scale).to(DK.dtype.element_ty), mask=mask_n[:, None])

# --- 4. Backward Kernel 2: dQ ---
@triton.jit
def _attn_bwd_dq_kernel(
    Q, K, V, sm_scale, DO, DQ, L, D,
    stride_qz, stride_qh, stride_qm, stride_qk,
    stride_kz, stride_kh, stride_kn, stride_kk,
    stride_vz, stride_vh, stride_vn, stride_vk,
    Z, H, N_CTX, HEAD_DIM: tl.constexpr, 
    BLOCK_M: tl.constexpr, BLOCK_N: tl.constexpr, CAUSAL: tl.constexpr
):
    off_hz = tl.program_id(0)
    start_m = tl.program_id(1) * BLOCK_M
    off_z, off_h = off_hz // H, off_hz % H
    offs_m, offs_k = start_m + tl.arange(0, BLOCK_M), tl.arange(0, HEAD_DIM)
    mask_m = offs_m < N_CTX
    
    q = tl.load(Q + off_z * stride_qz + off_h * stride_qh + offs_m[:, None] * stride_qm + offs_k[None, :] * stride_qk, mask=mask_m[:, None]).to(tl.float16)
    do = tl.load(DO + off_z * stride_qz + off_h * stride_qh + offs_m[:, None] * stride_qm + offs_k[None, :] * stride_qk, mask=mask_m[:, None]).to(tl.float16)
    l_i, di = tl.load(L + off_hz * N_CTX + offs_m, mask=mask_m), tl.load(D + off_hz * N_CTX + offs_m, mask=mask_m)
    dq = tl.zeros([BLOCK_M, HEAD_DIM], dtype=tl.float32)
    qk_scale = sm_scale * 1.44269504

    for start_n in range(0, start_m + BLOCK_M if CAUSAL else N_CTX, BLOCK_N):
        offs_n = start_n + tl.arange(0, BLOCK_N)
        mask_n = offs_n < N_CTX
        k = tl.load(K + off_z * stride_kz + off_h * stride_kh + offs_n[:, None] * stride_kn + offs_k[None, :], mask=mask_n[:, None]).to(tl.float16)
        v = tl.load(V + off_z * stride_vz + off_h * stride_vh + offs_n[:, None] * stride_vn + offs_k[None, :], mask=mask_n[:, None]).to(tl.float16)
        p = tl.math.exp2(tl.dot(q, tl.trans(k)) * qk_scale - l_i[:, None])
        if CAUSAL: p = tl.where(offs_m[:, None] >= offs_n[None, :], p, 0.0)
        ds = p * (tl.dot(do, tl.trans(v)) - di[:, None])
        dq += tl.dot(ds.to(tl.float16), k)
    tl.store(DQ + off_z * stride_qz + off_h * stride_qh + offs_m[:, None] * stride_qm + offs_k[None, :], (dq * qk_scale).to(DQ.dtype.element_ty), mask=mask_m[:, None])

# --- Python Wrapper ---
class _attention(torch.autograd.Function):
    @staticmethod
    def forward(ctx, q, k, v, causal, sm_scale):
        o = torch.empty_like(q)
        L = torch.empty((q.shape[0] * q.shape[1], q.shape[2]), device=q.device, dtype=torch.float32)
        grid = lambda META: (triton.cdiv(q.shape[2], META['BLOCK_M']), q.shape[0] * q.shape[1])
        _attn_fwd_kernel[grid](
            q, k, v, sm_scale, L, o, q.stride(0), q.stride(1), q.stride(2), q.stride(3),
            k.stride(0), k.stride(1), k.stride(2), k.stride(3), v.stride(0), v.stride(1), v.stride(2), v.stride(3),
            o.stride(0), o.stride(1), o.stride(2), o.stride(3), q.shape[0], q.shape[1], q.shape[2],
            HEAD_DIM=q.shape[-1], STAGE=3 if causal else 1
        )
        ctx.save_for_backward(q, k, v, o, L)
        ctx.sm_scale, ctx.causal = sm_scale, causal
        return o

    @staticmethod
    def backward(ctx, do):
        q, k, v, o, L = ctx.saved_tensors
        dq, dk, dv = torch.zeros_like(q), torch.zeros_like(k), torch.zeros_like(v)
        delta = torch.empty_like(L)
        Z, H, N_CTX = q.shape[0], q.shape[1], q.shape[2]
        _attn_bwd_preprocess[(triton.cdiv(N_CTX, 128), Z * H)](o, do, delta, Z, H, N_CTX, o.stride(0), o.stride(1), o.stride(2), o.stride(3), 128, q.shape[-1])
        _attn_bwd_dkdv_kernel[(Z * H, triton.cdiv(N_CTX, 128))](q, k, v, ctx.sm_scale, do, dk, dv, L, delta, q.stride(0), q.stride(1), q.stride(2), q.stride(3), k.stride(0), k.stride(1), k.stride(2), k.stride(3), v.stride(0), v.stride(1), v.stride(2), v.stride(3), Z, H, N_CTX, q.shape[-1], 32, 128, ctx.causal)
        _attn_bwd_dq_kernel[(Z * H, triton.cdiv(N_CTX, 128))](q, k, v, ctx.sm_scale, do, dq, L, delta, q.stride(0), q.stride(1), q.stride(2), q.stride(3), k.stride(0), k.stride(1), k.stride(2), k.stride(3), v.stride(0), v.stride(1), v.stride(2), v.stride(3), Z, H, N_CTX, q.shape[-1], 128, 32, ctx.causal)
        return dq, dk, dv, None, None

attention = _attention.apply

# --- 5. Data Collection Logic ---
def collect_data(BATCH=4, H=12, HEAD_DIM=64, seq_lengths=[1024, 2048, 4096, 8192]):
    results = []
    sm_scale = 0.5

    for N_CTX in seq_lengths:
        q_tri = torch.randn((BATCH, H, N_CTX, HEAD_DIM), device=DEVICE, dtype=torch.float16, requires_grad=True)
        k_tri = torch.randn((BATCH, H, N_CTX, HEAD_DIM), device=DEVICE, dtype=torch.float16)
        v_tri = torch.randn((BATCH, H, N_CTX, HEAD_DIM), device=DEVICE, dtype=torch.float16)
        
        if HAS_FLASH:
            q_fa = q_tri.transpose(1, 2).detach().requires_grad_()
            k_fa = k_tri.transpose(1, 2).detach()
            v_fa = v_tri.transpose(1, 2).detach()

        # 定义场景
        tri_fwd_nc = lambda: attention(q_tri, k_tri, v_tri, False, sm_scale)
        fa_fwd_nc = lambda: flash_attn_func(q_fa, k_fa, v_fa, causal=False)
        tri_fwd_c = lambda: attention(q_tri, k_tri, v_tri, True, sm_scale)
        fa_fwd_c = lambda: flash_attn_func(q_fa, k_fa, v_fa, causal=True)
        
        # Backward Setup
        out_tri = tri_fwd_c()
        do_tri = torch.randn_like(out_tri)
        tri_bwd = lambda: out_tri.backward(do_tri, retain_graph=True)
        
        if HAS_FLASH:
            out_fa = fa_fwd_c()
            do_fa = do_tri.transpose(1, 2).contiguous()
            fa_bwd = lambda: out_fa.backward(do_fa, retain_graph=True)

        def get_ms(fn): return triton.testing.do_bench(fn)

        # Multipliers: Fwd_NC=4.0, Fwd_C=2.0, Bwd_C=5.0
        configs = [
            ("Fwd_NonCausal", tri_fwd_nc, fa_fwd_nc, 4.0),
            ("Fwd_Causal", tri_fwd_c, fa_fwd_c, 2.0),
            ("Bwd_Causal", tri_bwd, fa_bwd if HAS_FLASH else None, 5.0)
        ]

        for label, tri_fn, fa_fn, multiplier in configs:
            ms_tri = get_ms(tri_fn)
            flops = multiplier * BATCH * H * N_CTX * N_CTX * HEAD_DIM
            res = {"N_CTX": N_CTX, "Mode": label, "Triton_ms": ms_tri, "Triton_TFLOPS": flops / ms_tri * 1e-9}
            if fa_fn:
                ms_fa = get_ms(fa_fn)
                res.update({"Flash2_ms": ms_fa, "Flash2_TFLOPS": flops / ms_fa * 1e-9})
            results.append(res)
            print(f"Collected: {label} @ {N_CTX}")

    return pd.DataFrame(results)

if __name__ == "__main__":
    df = collect_data()
    for mode in df['Mode'].unique():
        print(f"\n{'='*20} {mode} {'='*20}")
        print(df[df['Mode'] == mode][['N_CTX', 'Triton_ms', 'Flash2_ms', 'Triton_TFLOPS', 'Flash2_TFLOPS']])
    df.to_csv("flash_attn_performance.csv", index=False)