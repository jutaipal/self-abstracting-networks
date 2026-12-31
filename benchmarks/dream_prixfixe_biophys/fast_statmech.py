"""
Fast Exact O(L) Differentiable Statistical-Mechanics DP Engine (`fast_statmech.py`).

Provides zero-autograd-overhead exact forward-backward DP & exact reverse-mode adjoints
for:
  1. `statmech_1d_dp(E_tot, w)` — exact O(L) 1D hard-core steric exclusion
     (`ThermodynamicStericLayer`, `ConditionalThermodynamicStericLayer`)
  2. `joint_tf_nuc_dp(E_tf_tot, E_nuc, w_tf, w_nuc)` — exact O(L) simultaneous
     TF (w_tf=10 bp) + Nucleosome (w_nuc=147 bp) steric competition
     (`JointTFNucleosomeStatMechLayer`)

Backend strategy:
  - Compiles the pure-C + OpenMP kernel (`statmech_dp_cpu.c`, zero Python.h dependency)
    into `/tmp/libstatmech_dp_cpu.so` and runs the tiny sequential [N, L] scalar DP
    across multi-core CPU threads (eliminating O(L) GPU kernel launches and autograd
    graph nodes; transfers only ~80-160 KB per batch).
  - Cleanly falls back to TorchScript (`@torch.jit.script`) if `gcc` is unavailable.
  - Upcasts fp16/bf16 AMP inputs to fp32 inside log-space DP for numerical stability.
  - Exact machine-precision match (< 1e-13 in float64) vs. brute-force Python DP and
    passes `torch.autograd.gradcheck` on both CPU and CUDA.
"""

from __future__ import annotations

import ctypes
import hashlib
import os
import subprocess
from pathlib import Path
from typing import Optional, Tuple

import torch

_C_LIB: Optional[ctypes.CDLL] = None
_C_TRIED = False


def _load_omp_c_lib() -> Optional[ctypes.CDLL]:
    global _C_LIB, _C_TRIED
    if _C_TRIED:
        return _C_LIB
    _C_TRIED = True
    src = Path(__file__).resolve().parent / "statmech_dp_cpu.c"
    if not src.exists():
        return None
    h = hashlib.sha256(src.read_bytes()).hexdigest()[:12]
    so_path = Path(f"/tmp/libstatmech_dp_cpu_{h}.so")
    if not so_path.exists():
        tmp_so = Path(f"/tmp/libstatmech_dp_cpu_{h}.{os.getpid()}.so")
        try:
            subprocess.check_call(
                ["gcc", "-O3", "-march=native", "-fopenmp", "-shared", "-fPIC", str(src), "-lm", "-o", str(tmp_so)],
                stdout=subprocess.DEVNULL,
                stderr=subprocess.DEVNULL,
            )
            os.replace(tmp_so, so_path)
        except Exception:
            if tmp_so.exists():
                tmp_so.unlink(missing_ok=True)
            return None
    try:
        lib = ctypes.CDLL(str(so_path))
        c_void_p = ctypes.c_void_p
        c_int = ctypes.c_int
        lib.dp1d_fwd_f32.argtypes = [c_void_p, c_void_p, c_void_p, c_int, c_int, c_int]
        lib.dp1d_bwd_f32.argtypes = [c_void_p, c_void_p, c_void_p, c_void_p, c_void_p, c_void_p, c_int, c_int, c_int]
        lib.dp1d_fwd_f64.argtypes = [c_void_p, c_void_p, c_void_p, c_int, c_int, c_int]
        lib.dp1d_bwd_f64.argtypes = [c_void_p, c_void_p, c_void_p, c_void_p, c_void_p, c_void_p, c_int, c_int, c_int]
        lib.joint_dp_fwd_f32.argtypes = [c_void_p, c_void_p, c_void_p, c_void_p, c_int, c_int, c_int, c_int]
        lib.joint_dp_bwd_f32.argtypes = [
            c_void_p, c_void_p, c_void_p, c_void_p, c_void_p, c_void_p, c_void_p, c_void_p, c_int, c_int, c_int, c_int
        ]
        lib.joint_dp_fwd_f64.argtypes = [c_void_p, c_void_p, c_void_p, c_void_p, c_int, c_int, c_int, c_int]
        lib.joint_dp_bwd_f64.argtypes = [
            c_void_p, c_void_p, c_void_p, c_void_p, c_void_p, c_void_p, c_void_p, c_void_p, c_int, c_int, c_int, c_int
        ]
        _C_LIB = lib
    except Exception:
        _C_LIB = None
    return _C_LIB


# ---------------------------------------------------------------------------
# TorchScript Fallback
# ---------------------------------------------------------------------------

_jit_script = getattr(torch.jit, "script", lambda fn: fn)


@_jit_script
def _dp1d_fwd_jit(E_T: torch.Tensor, w: int) -> Tuple[torch.Tensor, torch.Tensor]:
    n_starts = E_T.shape[0]
    N = E_T.shape[1]
    L = n_starts + w - 1
    alpha_T = torch.zeros((L + 1, N), device=E_T.device, dtype=E_T.dtype)
    for t in range(1, L + 1):
        prev = alpha_T[t - 1]
        alpha_T[t] = torch.logaddexp(prev, alpha_T[t - w] + E_T[t - w]) if t >= w else prev
    beta_T = torch.zeros((L + 1, N), device=E_T.device, dtype=E_T.dtype)
    for rev_i in range(L):
        t = L - 1 - rev_i
        nxt = beta_T[t + 1]
        beta_T[t] = torch.logaddexp(nxt, beta_T[t + w] + E_T[t]) if t + w <= L else nxt
    return alpha_T, beta_T


@_jit_script
def _dp1d_bwd_jit(
    E_T: torch.Tensor,
    alpha_T: torch.Tensor,
    beta_T: torch.Tensor,
    ga_T: torch.Tensor,
    gb_T: torch.Tensor,
    w: int,
) -> torch.Tensor:
    L = alpha_T.shape[0] - 1
    gE_T = torch.zeros_like(E_T)
    for rev_i in range(L):
        t = L - rev_i
        gc = ga_T[t]
        if t >= w:
            sig = torch.exp(alpha_T[t - w] + E_T[t - w] - alpha_T[t])
            ga_T[t - 1] = ga_T[t - 1] + (1.0 - sig) * gc
            ga_T[t - w] = ga_T[t - w] + sig * gc
            gE_T[t - w] = sig * gc
        else:
            ga_T[t - 1] = ga_T[t - 1] + gc
    for t in range(L):
        gc = gb_T[t]
        if t + w <= L:
            sig = torch.exp(beta_T[t + w] + E_T[t] - beta_T[t])
            gb_T[t + 1] = gb_T[t + 1] + (1.0 - sig) * gc
            gb_T[t + w] = gb_T[t + w] + sig * gc
            gE_T[t] = gE_T[t] + sig * gc
        else:
            gb_T[t + 1] = gb_T[t + 1] + gc
    return gE_T


@_jit_script
def _joint_dp_fwd_jit(
    E_tf_T: torch.Tensor, E_nuc_T: torch.Tensor, w_tf: int, w_nuc: int
) -> Tuple[torch.Tensor, torch.Tensor]:
    n_tf_s = E_tf_T.shape[0]
    N = E_tf_T.shape[1]
    L = n_tf_s + w_tf - 1
    alpha_T = torch.zeros((L + 1, N), device=E_tf_T.device, dtype=E_tf_T.dtype)
    for t in range(1, L + 1):
        cur = alpha_T[t - 1]
        if t >= w_tf:
            cur = torch.logaddexp(cur, alpha_T[t - w_tf] + E_tf_T[t - w_tf])
        if t >= w_nuc:
            cur = torch.logaddexp(cur, alpha_T[t - w_nuc] + E_nuc_T[t - w_nuc])
        alpha_T[t] = cur
    beta_T = torch.zeros((L + 1, N), device=E_tf_T.device, dtype=E_tf_T.dtype)
    for rev_i in range(L):
        t = L - 1 - rev_i
        cur = beta_T[t + 1]
        if t + w_tf <= L:
            cur = torch.logaddexp(cur, beta_T[t + w_tf] + E_tf_T[t])
        if t + w_nuc <= L:
            cur = torch.logaddexp(cur, beta_T[t + w_nuc] + E_nuc_T[t])
        beta_T[t] = cur
    return alpha_T, beta_T


@_jit_script
def _joint_dp_bwd_jit(
    E_tf_T: torch.Tensor,
    E_nuc_T: torch.Tensor,
    alpha_T: torch.Tensor,
    beta_T: torch.Tensor,
    ga_T: torch.Tensor,
    gb_T: torch.Tensor,
    w_tf: int,
    w_nuc: int,
) -> Tuple[torch.Tensor, torch.Tensor]:
    L = alpha_T.shape[0] - 1
    gE_tf_T = torch.zeros_like(E_tf_T)
    gE_nuc_T = torch.zeros_like(E_nuc_T)
    for rev_i in range(L):
        t = L - rev_i
        gc = ga_T[t]
        a_t = alpha_T[t]
        ga_T[t - 1] = ga_T[t - 1] + torch.exp(alpha_T[t - 1] - a_t) * gc
        if t >= w_tf:
            p_tf = torch.exp(alpha_T[t - w_tf] + E_tf_T[t - w_tf] - a_t)
            ga_T[t - w_tf] = ga_T[t - w_tf] + p_tf * gc
            gE_tf_T[t - w_tf] = p_tf * gc
        if t >= w_nuc:
            p_nc = torch.exp(alpha_T[t - w_nuc] + E_nuc_T[t - w_nuc] - a_t)
            ga_T[t - w_nuc] = ga_T[t - w_nuc] + p_nc * gc
            gE_nuc_T[t - w_nuc] = p_nc * gc
    for t in range(L):
        gc = gb_T[t]
        b_t = beta_T[t]
        gb_T[t + 1] = gb_T[t + 1] + torch.exp(beta_T[t + 1] - b_t) * gc
        if t + w_tf <= L:
            p_tf = torch.exp(beta_T[t + w_tf] + E_tf_T[t] - b_t)
            gb_T[t + w_tf] = gb_T[t + w_tf] + p_tf * gc
            gE_tf_T[t] = gE_tf_T[t] + p_tf * gc
        if t + w_nuc <= L:
            p_nc = torch.exp(beta_T[t + w_nuc] + E_nuc_T[t] - b_t)
            gb_T[t + w_nuc] = gb_T[t + w_nuc] + p_nc * gc
            gE_nuc_T[t] = gE_nuc_T[t] + p_nc * gc
    return gE_tf_T, gE_nuc_T


# ---------------------------------------------------------------------------
# Autograd Functions
# ---------------------------------------------------------------------------

class _StatMech1DFunction(torch.autograd.Function):
    @staticmethod
    def forward(ctx, E_tot: torch.Tensor, w: int):
        orig_dtype = E_tot.dtype
        orig_dev = E_tot.device
        work_dtype = torch.float64 if orig_dtype == torch.float64 else torch.float32
        N, n_starts = E_tot.shape
        L = n_starts + w - 1

        lib = _load_omp_c_lib()
        if lib is not None:
            E_cpu = E_tot.detach().to(device="cpu", dtype=work_dtype).contiguous()
            alpha_cpu = torch.empty((N, L + 1), dtype=work_dtype)
            beta_cpu = torch.empty((N, L + 1), dtype=work_dtype)
            fn = lib.dp1d_fwd_f64 if work_dtype == torch.float64 else lib.dp1d_fwd_f32
            fn(E_cpu.data_ptr(), alpha_cpu.data_ptr(), beta_cpu.data_ptr(), N, L, w)
            ctx.use_c = True
            ctx.save_for_backward(E_cpu, alpha_cpu, beta_cpu)
            ctx.w = w
            ctx.L = L
            ctx.orig_dtype = orig_dtype
            ctx.orig_dev = orig_dev
            return (
                alpha_cpu.to(device=orig_dev, non_blocking=True),
                beta_cpu.to(device=orig_dev, non_blocking=True),
            )

        E_T = E_tot.to(work_dtype).transpose(0, 1).contiguous()
        alpha_T, beta_T = _dp1d_fwd_jit(E_T, w)
        ctx.use_c = False
        ctx.save_for_backward(E_T, alpha_T, beta_T)
        ctx.w = w
        ctx.L = L
        ctx.orig_dtype = orig_dtype
        ctx.orig_dev = orig_dev
        return alpha_T.transpose(0, 1).contiguous(), beta_T.transpose(0, 1).contiguous()

    @staticmethod
    def backward(ctx, grad_alpha: torch.Tensor, grad_beta: torch.Tensor):
        if ctx.use_c:
            E_cpu, alpha_cpu, beta_cpu = ctx.saved_tensors
            work_dtype = E_cpu.dtype
            N = E_cpu.shape[0]
            ga_cpu = (
                grad_alpha.detach().to(device="cpu", dtype=work_dtype).contiguous().clone()
                if grad_alpha is not None
                else torch.zeros_like(alpha_cpu)
            )
            gb_cpu = (
                grad_beta.detach().to(device="cpu", dtype=work_dtype).contiguous().clone()
                if grad_beta is not None
                else torch.zeros_like(beta_cpu)
            )
            gE_cpu = torch.empty_like(E_cpu)
            lib = _load_omp_c_lib()
            fn = lib.dp1d_bwd_f64 if work_dtype == torch.float64 else lib.dp1d_bwd_f32
            fn(
                E_cpu.data_ptr(), alpha_cpu.data_ptr(), beta_cpu.data_ptr(),
                ga_cpu.data_ptr(), gb_cpu.data_ptr(), gE_cpu.data_ptr(),
                N, ctx.L, ctx.w,
            )
            return gE_cpu.to(device=ctx.orig_dev, dtype=ctx.orig_dtype, non_blocking=True), None

        E_T, alpha_T, beta_T = ctx.saved_tensors
        work_dtype = E_T.dtype
        ga_T = (
            grad_alpha.to(work_dtype).transpose(0, 1).contiguous().clone()
            if grad_alpha is not None
            else torch.zeros_like(alpha_T)
        )
        gb_T = (
            grad_beta.to(work_dtype).transpose(0, 1).contiguous().clone()
            if grad_beta is not None
            else torch.zeros_like(beta_T)
        )
        gE_T = _dp1d_bwd_jit(E_T, alpha_T, beta_T, ga_T, gb_T, ctx.w)
        return gE_T.transpose(0, 1).contiguous().to(ctx.orig_dtype), None


class _JointTFNucFunction(torch.autograd.Function):
    @staticmethod
    def forward(ctx, E_tf_tot: torch.Tensor, E_nuc: torch.Tensor, w_tf: int, w_nuc: int):
        orig_dtype = E_tf_tot.dtype
        orig_dev = E_tf_tot.device
        work_dtype = torch.float64 if orig_dtype == torch.float64 else torch.float32
        N, n_tf_s = E_tf_tot.shape
        L = n_tf_s + w_tf - 1

        lib = _load_omp_c_lib()
        if lib is not None:
            E_tf_cpu = E_tf_tot.detach().to(device="cpu", dtype=work_dtype).contiguous()
            E_nc_cpu = E_nuc.detach().to(device="cpu", dtype=work_dtype).contiguous()
            alpha_cpu = torch.empty((N, L + 1), dtype=work_dtype)
            beta_cpu = torch.empty((N, L + 1), dtype=work_dtype)
            fn = lib.joint_dp_fwd_f64 if work_dtype == torch.float64 else lib.joint_dp_fwd_f32
            fn(
                E_tf_cpu.data_ptr(), E_nc_cpu.data_ptr(), alpha_cpu.data_ptr(), beta_cpu.data_ptr(),
                N, L, w_tf, w_nuc,
            )
            ctx.use_c = True
            ctx.save_for_backward(E_tf_cpu, E_nc_cpu, alpha_cpu, beta_cpu)
            ctx.w_tf = w_tf
            ctx.w_nuc = w_nuc
            ctx.L = L
            ctx.orig_dtype = orig_dtype
            ctx.orig_dev = orig_dev
            return (
                alpha_cpu.to(device=orig_dev, non_blocking=True),
                beta_cpu.to(device=orig_dev, non_blocking=True),
            )

        E_tf_T = E_tf_tot.to(work_dtype).transpose(0, 1).contiguous()
        E_nuc_T = E_nuc.to(work_dtype).transpose(0, 1).contiguous()
        alpha_T, beta_T = _joint_dp_fwd_jit(E_tf_T, E_nuc_T, w_tf, w_nuc)
        ctx.use_c = False
        ctx.save_for_backward(E_tf_T, E_nuc_T, alpha_T, beta_T)
        ctx.w_tf = w_tf
        ctx.w_nuc = w_nuc
        ctx.L = L
        ctx.orig_dtype = orig_dtype
        ctx.orig_dev = orig_dev
        return alpha_T.transpose(0, 1).contiguous(), beta_T.transpose(0, 1).contiguous()

    @staticmethod
    def backward(ctx, grad_alpha: torch.Tensor, grad_beta: torch.Tensor):
        if ctx.use_c:
            E_tf_cpu, E_nc_cpu, alpha_cpu, beta_cpu = ctx.saved_tensors
            work_dtype = E_tf_cpu.dtype
            N = E_tf_cpu.shape[0]
            ga_cpu = (
                grad_alpha.detach().to(device="cpu", dtype=work_dtype).contiguous().clone()
                if grad_alpha is not None
                else torch.zeros_like(alpha_cpu)
            )
            gb_cpu = (
                grad_beta.detach().to(device="cpu", dtype=work_dtype).contiguous().clone()
                if grad_beta is not None
                else torch.zeros_like(beta_cpu)
            )
            gE_tf_cpu = torch.empty_like(E_tf_cpu)
            gE_nc_cpu = torch.empty_like(E_nc_cpu)
            lib = _load_omp_c_lib()
            fn = lib.joint_dp_bwd_f64 if work_dtype == torch.float64 else lib.joint_dp_bwd_f32
            fn(
                E_tf_cpu.data_ptr(), E_nc_cpu.data_ptr(), alpha_cpu.data_ptr(), beta_cpu.data_ptr(),
                ga_cpu.data_ptr(), gb_cpu.data_ptr(), gE_tf_cpu.data_ptr(), gE_nc_cpu.data_ptr(),
                N, ctx.L, ctx.w_tf, ctx.w_nuc,
            )
            return (
                gE_tf_cpu.to(device=ctx.orig_dev, dtype=ctx.orig_dtype, non_blocking=True),
                gE_nc_cpu.to(device=ctx.orig_dev, dtype=ctx.orig_dtype, non_blocking=True),
                None,
                None,
            )

        E_tf_T, E_nuc_T, alpha_T, beta_T = ctx.saved_tensors
        work_dtype = E_tf_T.dtype
        ga_T = (
            grad_alpha.to(work_dtype).transpose(0, 1).contiguous().clone()
            if grad_alpha is not None
            else torch.zeros_like(alpha_T)
        )
        gb_T = (
            grad_beta.to(work_dtype).transpose(0, 1).contiguous().clone()
            if grad_beta is not None
            else torch.zeros_like(beta_T)
        )
        gE_tf_T, gE_nuc_T = _joint_dp_bwd_jit(
            E_tf_T, E_nuc_T, alpha_T, beta_T, ga_T, gb_T, ctx.w_tf, ctx.w_nuc
        )
        return (
            gE_tf_T.transpose(0, 1).contiguous().to(ctx.orig_dtype),
            gE_nuc_T.transpose(0, 1).contiguous().to(ctx.orig_dtype),
            None,
            None,
        )


def statmech_1d_dp(E_tot: torch.Tensor, w: int) -> Tuple[torch.Tensor, torch.Tensor]:
    """Exact differentiable O(L) 1D hard-core steric DP (OpenMP C / TorchScript fallback)."""
    return _StatMech1DFunction.apply(E_tot, w)


def joint_tf_nuc_dp(
    E_tf_tot: torch.Tensor, E_nuc: torch.Tensor, w_tf: int, w_nuc: int
) -> Tuple[torch.Tensor, torch.Tensor]:
    """Exact differentiable O(L) joint TF + nucleosome DP (OpenMP C / TorchScript fallback)."""
    return _JointTFNucFunction.apply(E_tf_tot, E_nuc, w_tf, w_nuc)


def _statmech_1d_dp_ref(E_tot: torch.Tensor, w: int) -> Tuple[torch.Tensor, torch.Tensor]:
    N, n_starts = E_tot.shape
    L = n_starts + w - 1
    alpha_list = [E_tot.new_zeros((N,))]
    for t in range(1, L + 1):
        prev = alpha_list[t - 1]
        alpha_list.append(torch.logaddexp(prev, alpha_list[t - w] + E_tot[:, t - w]) if t >= w else prev)
    alpha = torch.stack(alpha_list, dim=1)
    beta_list = [None] * (L + 1)
    beta_list[L] = E_tot.new_zeros((N,))
    for t in range(L - 1, -1, -1):
        nxt = beta_list[t + 1]
        beta_list[t] = torch.logaddexp(nxt, beta_list[t + w] + E_tot[:, t]) if t + w <= L else nxt
    beta = torch.stack(beta_list, dim=1)
    return alpha, beta


def _joint_tf_nuc_dp_ref(E_tf_tot: torch.Tensor, E_nuc: torch.Tensor, w_tf: int, w_nuc: int):
    N, n_tf_s = E_tf_tot.shape
    L = n_tf_s + w_tf - 1
    alpha_list = [E_tf_tot.new_zeros((N,))]
    for t in range(1, L + 1):
        cur = alpha_list[t - 1]
        if t >= w_tf:
            cur = torch.logaddexp(cur, alpha_list[t - w_tf] + E_tf_tot[:, t - w_tf])
        if t >= w_nuc:
            cur = torch.logaddexp(cur, alpha_list[t - w_nuc] + E_nuc[:, t - w_nuc])
        alpha_list.append(cur)
    alpha = torch.stack(alpha_list, dim=1)
    beta_list = [None] * (L + 1)
    beta_list[L] = E_tf_tot.new_zeros((N,))
    for t in range(L - 1, -1, -1):
        cur = beta_list[t + 1]
        if t + w_tf <= L:
            cur = torch.logaddexp(cur, beta_list[t + w_tf] + E_tf_tot[:, t])
        if t + w_nuc <= L:
            cur = torch.logaddexp(cur, beta_list[t + w_nuc] + E_nuc[:, t])
        beta_list[t] = cur
    beta = torch.stack(beta_list, dim=1)
    return alpha, beta


def run_verification_and_bench() -> None:
    import time

    dev = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    lib = _load_omp_c_lib()
    print(f"Backend: {'OpenMP C (compiled)' if lib is not None else 'TorchScript fallback'} | device={dev}")
    torch.manual_seed(0)

    # 1. Exact float64 forward + backward match & gradcheck for 1D DP
    E1 = torch.randn(4, 20, device=dev, dtype=torch.float64, requires_grad=True)
    E1_r = E1.detach().clone().requires_grad_(True)
    a_t, b_t = statmech_1d_dp(E1, 8)
    a_r, b_r = _statmech_1d_dp_ref(E1_r, 8)
    fwd_err = max(float((a_t.detach() - a_r.detach()).abs().max()), float((b_t.detach() - b_r.detach()).abs().max()))
    wa, wb = torch.randn_like(a_t), torch.randn_like(b_t)
    (a_t * wa + b_t * wb).sum().backward()
    (a_r * wa + b_r * wb).sum().backward()
    bwd_err = float((E1.grad - E1_r.grad).abs().max())
    assert fwd_err < 1e-13 and bwd_err < 1e-13, f"1D DP mismatch: fwd={fwd_err}, bwd={bwd_err}"
    assert torch.autograd.gradcheck(
        lambda x: statmech_1d_dp(x, 6),
        (torch.randn(2, 12, device=dev, dtype=torch.float64, requires_grad=True),),
    )
    print(f"[PASS] statmech_1d_dp float64 exact (fwd={fwd_err:.2e}, bwd={bwd_err:.2e}) + gradcheck PASS")

    # 2. Exact float64 match & gradcheck for Joint TF + Nuc DP
    Etf = torch.randn(3, 35, device=dev, dtype=torch.float64, requires_grad=True)
    Enc = torch.randn(3, 21, device=dev, dtype=torch.float64, requires_grad=True)
    Etf_r, Enc_r = Etf.detach().clone().requires_grad_(True), Enc.detach().clone().requires_grad_(True)
    a2_t, b2_t = joint_tf_nuc_dp(Etf, Enc, 6, 20)
    a2_r, b2_r = _joint_tf_nuc_dp_ref(Etf_r, Enc_r, 6, 20)
    fwd_err2 = max(float((a2_t.detach() - a2_r.detach()).abs().max()), float((b2_t.detach() - b2_r.detach()).abs().max()))
    wa2, wb2 = torch.randn_like(a2_t), torch.randn_like(b2_t)
    (a2_t * wa2 + b2_t * wb2).sum().backward()
    (a2_r * wa2 + b2_r * wb2).sum().backward()
    bwd_err2 = max(float((Etf.grad - Etf_r.grad).abs().max()), float((Enc.grad - Enc_r.grad).abs().max()))
    assert fwd_err2 < 1e-13 and bwd_err2 < 1e-13
    assert torch.autograd.gradcheck(
        lambda x, y: joint_tf_nuc_dp(x, y, 4, 10),
        (
            torch.randn(2, 13, device=dev, dtype=torch.float64, requires_grad=True),
            torch.randn(2, 7, device=dev, dtype=torch.float64, requires_grad=True),
        ),
    )
    print(f"[PASS] joint_tf_nuc_dp float64 exact (fwd={fwd_err2:.2e}, bwd={bwd_err2:.2e}) + gradcheck PASS")

    # 3. Benchmark on GPU (with full GPU->CPU->GPU roundtrip!)
    for label, fn_ref, fn_fast, args_fn in [
        ("1D StatMech (N=256, L=80, w=8)", _statmech_1d_dp_ref, statmech_1d_dp,
         lambda: (torch.randn(256, 73, device=dev, requires_grad=True), 8)),
        ("1D StatMech (N=256, L=200, w=8)", _statmech_1d_dp_ref, statmech_1d_dp,
         lambda: (torch.randn(256, 193, device=dev, requires_grad=True), 8)),
        ("Joint TF+Nuc (N=64, L=500, w=10/147)", _joint_tf_nuc_dp_ref, joint_tf_nuc_dp,
         lambda: (
             torch.randn(64, 491, device=dev, requires_grad=True),
             torch.randn(64, 354, device=dev, requires_grad=True),
             10, 147,
         )),
    ]:
        t_res = {}
        for name, fn in [("py_ref", fn_ref), ("omp_c_dp", fn_fast)]:
            a_in = args_fn()
            for _ in range(3):
                o1, o2 = fn(*a_in)
                (o1.sum() + o2.sum()).backward()
            if dev.type == "cuda":
                torch.cuda.synchronize()
            t0 = time.perf_counter()
            for _ in range(20):
                o1, o2 = fn(*a_in)
                (o1.sum() + o2.sum()).backward()
            if dev.type == "cuda":
                torch.cuda.synchronize()
            t_res[name] = (time.perf_counter() - t0) / 20.0 * 1000.0
        print(f"[BENCH] {label:36s} | py_ref={t_res['py_ref']:7.2f} ms | omp_c_dp={t_res['omp_c_dp']:5.2f} ms | speedup={t_res['py_ref']/t_res['omp_c_dp']:6.1f}x")


if __name__ == "__main__":
    run_verification_and_bench()
