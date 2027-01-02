"""Zero-torch-at-import GPU headroom guard & adaptive capacity sizing (`san.hasa.gpu_guard`).

Enforces H-ASA's default paired Crystal + Neural-Residue execution policy:
  1. If a GPU (CUDA or Apple Silicon MPS) + PyTorch are available AND GPU utilization and
     VRAM pressure are below configured safety thresholds, paired Crystal + Neural Residue
     runs automatically by default.
  2. If a GPU is present but currently heavily utilized or low on free VRAM, emits a clear
     warning and falls back gracefully to interpretable Crystal-only symbolic abstraction
     (noting that GPU demand drops sharply once Crystal absorbs structure).
  3. Provides `compute_adaptive_fluid_width()` implementing Lean 4 Theorem 5
     (`gpu_capacity_shrinkage_and_zero_collapse`): as iterative self-abstraction deflates
     remaining residual variance, Fluid hidden width and GPU memory shrink monotonically.
"""
from __future__ import annotations

import importlib.util
import math
import platform
import subprocess
import sys
import warnings
from dataclasses import asdict, dataclass
from typing import Any, Dict, Optional


@dataclass(frozen=True)
class GPUResourceStatus:
    """Snapshot of GPU availability, headroom, and neural-residue routing decision."""

    torch_available: bool
    gpu_available: bool
    device: str                             # "cuda" | "mps" | "cpu"
    gpu_name: Optional[str] = None
    total_vram_mb: Optional[float] = None
    free_vram_mb: Optional[float] = None
    used_vram_mb: Optional[float] = None
    vram_used_frac: Optional[float] = None
    gpu_util_pct: Optional[float] = None
    should_enable_neural_residue: bool = False
    fallback_triggered: bool = False
    fallback_reason: Optional[str] = None
    warning_message: Optional[str] = None

    def to_dict(self) -> Dict[str, Any]:
        d = asdict(self)
        for k in ("total_vram_mb", "free_vram_mb", "used_vram_mb", "gpu_util_pct"):
            if d[k] is not None:
                d[k] = round(float(d[k]), 2)
        if d["vram_used_frac"] is not None:
            d["vram_used_frac"] = round(float(d["vram_used_frac"]), 4)
        return d


def _probe_nvidia_smi() -> Optional[Dict[str, Any]]:
    """Lightweight zero-torch probe of NVIDIA GPU utilization and VRAM via `nvidia-smi`."""
    try:
        proc = subprocess.run(
            [
                "nvidia-smi",
                "--query-gpu=name,utilization.gpu,memory.used,memory.free,memory.total",
                "--format=csv,noheader,nounits",
            ],
            capture_output=True,
            text=True,
            timeout=2.0,
            check=False,
        )
        if proc.returncode != 0 or not proc.stdout.strip():
            return None
        line = proc.stdout.strip().splitlines()[0]
        parts = [p.strip() for p in line.split(",")]
        if len(parts) < 5:
            return None
        name = parts[0]
        util = float(parts[1])
        used_mb = float(parts[2])
        free_mb = float(parts[3])
        total_mb = max(float(parts[4]), 1.0)
        return {
            "backend": "cuda",
            "gpu_name": name,
            "gpu_util_pct": util,
            "used_vram_mb": used_mb,
            "free_vram_mb": free_mb,
            "total_vram_mb": total_mb,
            "vram_used_frac": used_mb / total_mb,
        }
    except Exception:
        return None


def _probe_apple_mps(torch_available: bool) -> Optional[Dict[str, Any]]:
    """Lightweight zero-torch check for Apple Silicon unified-memory MPS availability."""
    if not torch_available:
        return None
    if platform.system() != "Darwin" or platform.machine().lower() not in ("arm64", "aarch64"):
        return None
    return {
        "backend": "mps",
        "gpu_name": "Apple Silicon MPS",
        "gpu_util_pct": None,
        "used_vram_mb": None,
        "free_vram_mb": None,
        "total_vram_mb": None,
        "vram_used_frac": None,
    }


def assess_gpu_headroom(
    *,
    min_free_vram_mb: float = 512.0,
    max_vram_used_frac: float = 0.85,
    max_gpu_util_pct: float = 85.0,
    neural_residue_mode: str = "auto",
    emit_warning: bool = True,
    _probe_override: Optional[Dict[str, Any]] = None,
) -> GPUResourceStatus:
    """Assess whether to run paired Crystal + Neural Residue by default or fall back with warning.

    Does NOT import `torch` at call time (`importlib.util.find_spec("torch")` + `nvidia-smi`),
    preserving zero-torch top-level and GUI status-check hygiene.

    Parameters
    ----------
    min_free_vram_mb : float
        Minimum free GPU memory (MiB) required to auto-enable neural residue.
    max_vram_used_frac : float
        Maximum fraction of total VRAM already in use before triggering safe fallback.
    max_gpu_util_pct : float
        Maximum instantaneous GPU compute utilization (%) before triggering safe fallback.
    neural_residue_mode : {"auto", "always", "off"}
        - `"auto"` (default): always run paired Crystal + Neural Residue if GPU & headroom allow;
          fall back cleanly to Crystal-only with a warning if GPU pressure is too high or absent.
        - `"always"`: enable neural residue if PyTorch is installed (uses GPU when headroom
          allows, otherwise falls back to CPU with warning if GPU is busy/unavailable).
        - `"off"`: disable neural residue (pure interpretable Crystal-only).
    """
    mode = str(neural_residue_mode or "auto").strip().lower()
    if mode not in ("auto", "always", "off"):
        raise ValueError(f"neural_residue_mode must be 'auto', 'always', or 'off', got {neural_residue_mode!r}")

    if _probe_override is not None:
        torch_avail = bool(_probe_override.get("torch_available", True))
        probe = _probe_override.get("gpu")
    else:
        torch_avail = importlib.util.find_spec("torch") is not None
        probe = _probe_nvidia_smi()
        if probe is None:
            probe = _probe_apple_mps(torch_avail)

    gpu_avail = probe is not None
    gpu_name = None if probe is None else probe.get("gpu_name")
    total_mb = None if probe is None else probe.get("total_vram_mb")
    free_mb = None if probe is None else probe.get("free_vram_mb")
    used_mb = None if probe is None else probe.get("used_vram_mb")
    used_frac = None if probe is None else probe.get("vram_used_frac")
    util_pct = None if probe is None else probe.get("gpu_util_pct")
    backend = "cpu" if probe is None else str(probe.get("backend", "cuda"))

    if mode == "off":
        return GPUResourceStatus(
            torch_available=torch_avail,
            gpu_available=gpu_avail,
            device="cpu",
            gpu_name=gpu_name,
            total_vram_mb=total_mb,
            free_vram_mb=free_mb,
            used_vram_mb=used_mb,
            vram_used_frac=used_frac,
            gpu_util_pct=util_pct,
            should_enable_neural_residue=False,
            fallback_triggered=False,
            fallback_reason="disabled_by_user",
            warning_message=None,
        )

    if not torch_avail:
        msg = (
            "PyTorch is not installed in this environment; falling back to zero-dependency "
            "interpretable Crystal-only self-abstraction."
        )
        if emit_warning and mode == "always":
            warnings.warn(msg, UserWarning, stacklevel=2)
        return GPUResourceStatus(
            torch_available=False,
            gpu_available=gpu_avail,
            device="cpu",
            gpu_name=gpu_name,
            total_vram_mb=total_mb,
            free_vram_mb=free_mb,
            used_vram_mb=used_mb,
            vram_used_frac=used_frac,
            gpu_util_pct=util_pct,
            should_enable_neural_residue=False,
            fallback_triggered=True,
            fallback_reason="torch_not_installed",
            warning_message=msg,
        )

    # Evaluate GPU headroom if a GPU is present
    gpu_overloaded_reasons = []
    if gpu_avail:
        if free_mb is not None and float(free_mb) < float(min_free_vram_mb):
            gpu_overloaded_reasons.append(
                f"free VRAM {free_mb:.0f} MiB < {min_free_vram_mb:.0f} MiB minimum"
            )
        if used_frac is not None and float(used_frac) > float(max_vram_used_frac):
            gpu_overloaded_reasons.append(
                f"VRAM usage {100.0 * used_frac:.1f}% > {100.0 * max_vram_used_frac:.0f}% limit"
            )
        if util_pct is not None and float(util_pct) > float(max_gpu_util_pct):
            gpu_overloaded_reasons.append(
                f"GPU utilization {util_pct:.0f}% > {max_gpu_util_pct:.0f}% limit"
            )

    if gpu_avail and not gpu_overloaded_reasons:
        return GPUResourceStatus(
            torch_available=True,
            gpu_available=True,
            device=backend,
            gpu_name=gpu_name,
            total_vram_mb=total_mb,
            free_vram_mb=free_mb,
            used_vram_mb=used_mb,
            vram_used_frac=used_frac,
            gpu_util_pct=util_pct,
            should_enable_neural_residue=True,
            fallback_triggered=False,
            fallback_reason=None,
            warning_message=None,
        )

    if gpu_avail and gpu_overloaded_reasons:
        detail = "; ".join(gpu_overloaded_reasons)
        if mode == "always":
            msg = (
                f"GPU '{gpu_name}' load is currently too high ({detail}); running neural residue "
                f"on CPU fallback instead. (GPU demand will drop sharply once Crystal self-abstraction "
                f"compresses the residue.)"
            )
            if emit_warning:
                warnings.warn(msg, UserWarning, stacklevel=2)
            return GPUResourceStatus(
                torch_available=True,
                gpu_available=True,
                device="cpu",
                gpu_name=gpu_name,
                total_vram_mb=total_mb,
                free_vram_mb=free_mb,
                used_vram_mb=used_mb,
                vram_used_frac=used_frac,
                gpu_util_pct=util_pct,
                should_enable_neural_residue=True,
                fallback_triggered=True,
                fallback_reason="gpu_high_load_cpu_fallback",
                warning_message=msg,
            )
        msg = (
            f"GPU '{gpu_name}' load is currently too high ({detail}); falling back to interpretable "
            f"Crystal-only self-abstraction. (This pressure is typically brief: GPU demand falls "
            f"dramatically once Crystal absorbs structure from the neural residue.)"
        )
        if emit_warning:
            warnings.warn(msg, UserWarning, stacklevel=2)
        return GPUResourceStatus(
            torch_available=True,
            gpu_available=True,
            device="cpu",
            gpu_name=gpu_name,
            total_vram_mb=total_mb,
            free_vram_mb=free_mb,
            used_vram_mb=used_mb,
            vram_used_frac=used_frac,
            gpu_util_pct=util_pct,
            should_enable_neural_residue=False,
            fallback_triggered=True,
            fallback_reason="gpu_high_load_crystal_fallback",
            warning_message=msg,
        )

    # No GPU detected
    if mode == "always":
        msg = (
            "No GPU detected; running paired Crystal + Neural Residue on CPU as requested "
            "(neural_residue_mode='always')."
        )
        return GPUResourceStatus(
            torch_available=True,
            gpu_available=False,
            device="cpu",
            should_enable_neural_residue=True,
            fallback_triggered=True,
            fallback_reason="no_gpu_cpu_mode",
            warning_message=msg,
        )

    msg = (
        "No GPU with free headroom detected; defaulting to fast interpretable Crystal-only "
        "self-abstraction (set neural_residue_mode='always' to run neural residue on CPU)."
    )
    return GPUResourceStatus(
        torch_available=True,
        gpu_available=False,
        device="cpu",
        should_enable_neural_residue=False,
        fallback_triggered=True,
        fallback_reason="no_gpu_crystal_fallback",
        warning_message=msg,
    )


def compute_adaptive_fluid_width(
    base_width: int,
    residual_var_ratio: float,
    *,
    min_width: int = 16,
) -> int:
    """Monotone neural-width shrinkage envelope (Lean 4 Thm 5: `gpu_capacity_shrinkage_and_zero_collapse`).

    As Crystal absorbs structure and `residual_var_ratio = Var(y - f_C) / Var(y)` drops toward 0,
    the required Fluid hidden width shrinks proportionally to `sqrt(residual_var_ratio)` (snapped
    to clean multiples of 8 for tensor-core efficiency), cutting GPU memory and compute each round.
    """
    bw = max(8, int(base_width))
    mw = min(bw, max(8, int(min_width)))
    rv = max(0.0, min(1.0, float(residual_var_ratio)))
    raw = bw * math.sqrt(rv)
    snapped = int(round(raw / 8.0) * 8)
    return max(mw, min(bw, snapped))


def query_live_gpu_memory_mb() -> Optional[float]:
    """Return current PyTorch CUDA allocated memory in MiB if torch is already loaded & CUDA active."""
    if "torch" not in sys.modules:
        return None
    try:
        torch = sys.modules["torch"]
        if torch.cuda.is_available():
            return round(float(torch.cuda.memory_allocated() / (1024.0 * 1024.0)), 3)
    except Exception:
        pass
    return None


__all__ = [
    "GPUResourceStatus",
    "assess_gpu_headroom",
    "compute_adaptive_fluid_width",
    "query_live_gpu_memory_mb",
]
