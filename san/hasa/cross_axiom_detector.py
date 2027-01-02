"""Generalized Cross-Representation Signal Detector & Custom SAN Primitive.

Detects whether an observed numeric or binary stream that appears unstructured
in its native coordinate representation (Representation A) is actually derived
from a low-information abstraction in a dual representation (Representation B:
geometric constants, irrational phase rotations, warped deterministic maps,
sparse dual/Fourier bases, or quantized continued-fraction ratios) — WITHOUT
knowing the coordinate frame, scale, sign, stride, or starting offset.

Four orthogonal, null-calibrated channels:
  1. `digit_comb`: Multi-constant, multi-stride, polarity-invariant early-digit
     rolling-hash comb (`pi, sqrt2, phi, e, ln2, sqrt3` + custom user banks),
     gated by exact Kraft / union-bound `p <= M_teeth * 2^(-L)`.
  2. `ordinal_dynamical_comb`: Coordinate-warp-invariant (`x -> h(x)`) and
     offset-invariant (`k0` arbitrary, even `10^61`) Bandt-Pompe ordinal
     permutation entropy (`m=4, 5`) + Sturmian 8-mer collapse vs. matched
     in-sample permutation null.
  3. `dual_spectral_sparsity_comb`: Generalized dual-basis compression check
     (FFT spectral flatness / Wiener entropy & top-k energy concentration vs.
     matched in-sample permutation null) — catches signals that look dense in
     Representation A yet collapse to a few modes in Representation B.
  4. `cf_quantization_comb`: Mobius-invariant Continued-Fraction / Khinchin
     comb (`K0 = 2.685452...`, Gauss-Kuzmin `P(a <= 2) = log2(3/2)`), catching
     discrete quantization, small rational ratios, and quadratic surds.

Also provides:
  - `cross_representation_primitive`: stateless custom primitive transform
    projecting features into dual-representation coordinates.
  - `build_cross_representation_pillar`: drop-in `ExternalEKIPillar` for
    `HASAOrchestrator` (GIGO-safe: abstains on pure noise, validates strictly
    on `val_screen`, leaves final acceptance to `Tier0Gatekeeper`).
"""

from __future__ import annotations

import math
from collections import Counter
from dataclasses import asdict, dataclass, field
from typing import Any, Dict, List, Mapping, Optional, Sequence, Tuple

import numpy as np

from .orchestrator import ExternalEKIPillar


# ============================================================================
# EXACT INTEGER HIGH-PRECISION CONSTANT GENERATORS (ZERO FLOATING-POINT DRIFT)
# ============================================================================
def _isqrt_bits(radicand: int, n_bits: int) -> str:
    scaled = radicand << (2 * n_bits)
    root = math.isqrt(scaled)
    int_part = math.isqrt(radicand)
    frac = root - (int_part << n_bits)
    return format(frac, f"0{n_bits}b")


def _pi_bits(n_bits: int) -> str:
    extra = 64
    scale = 1 << (n_bits + extra)

    def arccot(x: int) -> int:
        x2 = x * x
        term = scale // x
        total = term
        k = 1
        while term > 0:
            term //= x2
            contrib = term // (2 * k + 1)
            if k % 2 == 1:
                total -= contrib
            else:
                total += contrib
            k += 1
        return total

    pi_scaled = 4 * (4 * arccot(5) - arccot(239))
    frac = pi_scaled - (3 << (n_bits + extra))
    return format(frac >> extra, f"0{n_bits}b")


def _e_bits(n_bits: int) -> str:
    extra = 64
    scale = 1 << (n_bits + extra)
    total = scale
    term = scale
    k = 1
    while term > 0:
        term //= k
        total += term
        k += 1
    frac = total - (2 << (n_bits + extra))
    return format(frac >> extra, f"0{n_bits}b")


def _ln2_bits(n_bits: int) -> str:
    extra = 64
    scale = 1 << (n_bits + extra)
    total = 0
    pow3 = scale // 3
    k = 0
    while pow3 > 0:
        total += pow3 // (2 * k + 1)
        pow3 //= 9
        k += 1
    return format((2 * total) >> extra, f"0{n_bits}b")


def build_default_constant_bank(n_bits: int = 16384) -> Dict[str, str]:
    """Build exact fractional binary expansions for 6 canonical low-K constants."""
    sqrt5 = _isqrt_bits(5, n_bits + 1)
    phi_frac = "1" + sqrt5[:-1]
    return {
        "pi": _pi_bits(n_bits),
        "sqrt2": _isqrt_bits(2, n_bits),
        "phi": phi_frac[:n_bits],
        "e": _e_bits(n_bits),
        "ln2": _ln2_bits(n_bits),
        "sqrt3": _isqrt_bits(3, n_bits),
    }


# ============================================================================
# TYPED REPORTS
# ============================================================================
@dataclass
class DigitCombHit:
    constant: str = "none"
    stride: int = 1
    inverted: bool = False
    offset: int = -1
    matched_bits: int = 0
    kraft_p_bound: float = 1.0
    detected: bool = False


@dataclass
class CrossRepresentationReport:
    detected: bool
    winning_channel: str
    confidence_z: float
    kraft_p_bound: float
    summary: str
    digit_comb: DigitCombHit
    ordinal_dynamical: Optional[Dict[str, Any]] = None
    dual_spectral: Optional[Dict[str, Any]] = None
    cf_quantization: Optional[Dict[str, Any]] = None
    dominant_dual_freqs: List[float] = field(default_factory=list)

    def to_dict(self) -> Dict[str, Any]:
        return {
            "detected": self.detected,
            "winning_channel": self.winning_channel,
            "confidence_z": round(float(self.confidence_z), 3),
            "kraft_p_bound": float(self.kraft_p_bound),
            "summary": self.summary,
            "digit_comb": asdict(self.digit_comb),
            "ordinal_dynamical": self.ordinal_dynamical,
            "dual_spectral": self.dual_spectral,
            "cf_quantization": self.cf_quantization,
            "dominant_dual_freqs": list(self.dominant_dual_freqs),
        }


# ============================================================================
# GENERALIZED 4-CHANNEL CROSS-REPRESENTATION SIGNAL DETECTOR
# ============================================================================
class CrossRepresentationDetector:
    """Coordinate-frame-invariant detector of signal from another representation.

    Parameters
    ----------
    bank_bits:
        Number of exact fractional bits indexed per constant in Channel 1.
    strides:
        Digit strides tested by Channel 1 (handles spatial/velocity striding).
    probe_len:
        Exact rolling-hash probe width in bits (default 32).
    kraft_p_threshold:
        Strict Kraft/Bonferroni false-positive threshold for Channel 1.
    z_threshold:
        Minimum null-calibrated z-score for Channels 2-4 (default 4.0 sigma).
    extra_constants:
        Optional mapping `{name: bit_string}` extending Channel 1 with custom
        user/domain low-Kolmogorov bit generators.
    """

    def __init__(
        self,
        *,
        bank_bits: int = 16384,
        strides: Tuple[int, ...] = (1, 2, 3, 4, 5, 8),
        probe_len: int = 32,
        kraft_p_threshold: float = 1e-4,
        z_threshold: float = 4.0,
        extra_constants: Optional[Mapping[str, str]] = None,
    ) -> None:
        self.bank_bits = int(bank_bits)
        self.strides = tuple(int(s) for s in strides)
        self.probe_len = int(probe_len)
        self.kraft_p_threshold = float(kraft_p_threshold)
        self.z_threshold = float(z_threshold)

        self.bank: Dict[str, str] = build_default_constant_bank(self.bank_bits)
        if extra_constants:
            for k, v in extra_constants.items():
                self.bank[str(k)] = str(v)

        self._index: Dict[int, List[Tuple[str, int, bool, int]]] = {}
        self._sequences: Dict[Tuple[str, int, bool], str] = {}
        self.total_teeth = 0
        self._build_digit_index()

    def _build_digit_index(self) -> None:
        L = self.probe_len
        mask = (1 << L) - 1
        for cname, bits in self.bank.items():
            for s in self.strides:
                strided = bits[::s]
                if len(strided) < L + 8:
                    continue
                for inv in (False, True):
                    seq = (
                        strided.translate(str.maketrans("01", "10"))
                        if inv
                        else strided
                    )
                    self._sequences[(cname, s, inv)] = seq
                    val = int(seq[:L], 2)
                    self._index.setdefault(val, []).append((cname, s, inv, 0))
                    n_pos = len(seq) - L + 1
                    self.total_teeth += n_pos
                    for pos in range(1, n_pos):
                        val = ((val << 1) & mask) | (1 if seq[pos + L - 1] == "1" else 0)
                        self._index.setdefault(val, []).append((cname, s, inv, pos))

    # --- Channel 1: Early-Digit & Stride Multi-Constant Comb ---
    def scan_digits(self, bits: str) -> DigitCombHit:
        L = self.probe_len
        if len(bits) < L:
            return DigitCombHit()
        mask = (1 << L) - 1
        best = DigitCombHit()
        n_queries = min(len(bits) - L + 1, 256)
        total_trials = max(1, self.total_teeth * n_queries)

        val = int(bits[:L], 2)
        for q in range(n_queries):
            if q > 0:
                val = ((val << 1) & mask) | (1 if bits[q + L - 1] == "1" else 0)
            hits = self._index.get(val)
            if not hits:
                continue
            for cname, s, inv, pos in hits:
                seq = self._sequences[(cname, s, inv)]
                max_ext = min(len(bits) - q, len(seq) - pos)
                mlen = L
                while mlen < max_ext and bits[q + mlen] == seq[pos + mlen]:
                    mlen += 1
                if mlen > best.matched_bits:
                    p_bound = min(1.0, total_trials * (2.0 ** (-mlen)))
                    best = DigitCombHit(
                        constant=cname,
                        stride=s,
                        inverted=inv,
                        offset=pos * s,
                        matched_bits=mlen,
                        kraft_p_bound=p_bound,
                        detected=(p_bound < self.kraft_p_threshold),
                    )
        return best

    # --- Channel 2: Coordinate-Warp-Invariant Dynamical & Sturmian Comb ---
    @staticmethod
    def ordinal_permutation_entropy(x: np.ndarray, order: int = 4) -> float:
        x = np.asarray(x, dtype=np.float64).ravel()
        n = len(x)
        if n < order + 5:
            return 1.0
        counts: Counter = Counter()
        for i in range(n - order + 1):
            w = x[i : i + order]
            pat = tuple(int(k) for k in np.argsort(w, kind="mergesort"))
            counts[pat] += 1
        total = n - order + 1
        h = -sum((c / total) * math.log2(c / total) for c in counts.values())
        h_max = math.log2(math.factorial(order))
        return float(h / h_max) if h_max > 0 else 1.0

    def scan_ordinal_dynamical(
        self, x: np.ndarray, *, n_shuffles: int = 32, seed: int = 42
    ) -> Dict[str, Any]:
        x = np.asarray(x, dtype=np.float64).ravel()
        rng = np.random.default_rng(seed)
        med = float(np.median(x))
        bits = "".join("1" if v >= med else "0" for v in x)
        real_8 = len({bits[i : i + 8] for i in range(max(0, len(bits) - 7))})
        real_pe4 = self.ordinal_permutation_entropy(x, order=4)
        real_pe5 = self.ordinal_permutation_entropy(x, order=5)

        n8, np4, np5 = [], [], []
        for _ in range(n_shuffles):
            xs = rng.permutation(x)
            bs = "".join("1" if v >= med else "0" for v in xs)
            n8.append(float(len({bs[i : i + 8] for i in range(max(0, len(bs) - 7))})))
            np4.append(self.ordinal_permutation_entropy(xs, order=4))
            np5.append(self.ordinal_permutation_entropy(xs, order=5))

        def z_drop(rv: float, narr: List[float]) -> float:
            return (float(np.mean(narr)) - rv) / (float(np.std(narr)) + 1e-9)

        z8 = z_drop(float(real_8), n8)
        z4 = z_drop(real_pe4, np4)
        z5 = z_drop(real_pe5, np5)
        max_z = max(z8, z4, z5)
        return {
            "distinct_8mers_real": int(real_8),
            "distinct_8mers_null_mean": round(float(np.mean(n8)), 2),
            "z_8mer": round(z8, 2),
            "pe4_real": round(real_pe4, 5),
            "z_pe4": round(z4, 2),
            "pe5_real": round(real_pe5, 5),
            "z_pe5": round(z5, 2),
            "max_z": round(max_z, 2),
            "detected": bool(max_z >= self.z_threshold),
        }

    # --- Channel 3: Generalized Dual-Basis Spectral Sparsity Comb ---
    @staticmethod
    def _spectral_metrics(x: np.ndarray) -> Tuple[float, float, List[float]]:
        """Return (spectral_flatness, top3_energy_frac, top3_normalized_freqs)."""
        xc = x - float(np.mean(x))
        if float(np.std(xc)) <= 1e-12 or len(xc) < 16:
            return 1.0, 0.0, []
        spec = np.abs(np.fft.rfft(xc))[1:] ** 2  # exclude DC
        if len(spec) < 4:
            return 1.0, 0.0, []
        total = float(np.sum(spec)) + 1e-30
        norm_p = spec / total
        flatness = float(math.exp(float(np.mean(np.log(norm_p + 1e-18)))) / (float(np.mean(norm_p)) + 1e-18))
        order = np.argsort(norm_p)[::-1]
        k = min(3, len(order))
        top_frac = float(np.sum(norm_p[order[:k]]))
        freqs = np.fft.rfftfreq(len(xc), d=1.0)[1:]
        top_freqs = [float(freqs[int(idx)]) for idx in order[:k]]
        return flatness, top_frac, top_freqs

    def scan_dual_spectral(
        self, x: np.ndarray, *, n_shuffles: int = 32, seed: int = 43
    ) -> Dict[str, Any]:
        x = np.asarray(x, dtype=np.float64).ravel()
        # Apply rank-normal transform so Channel 3 is ALSO robust to monotonic warps!
        n = len(x)
        ranks = np.empty(n, dtype=np.float64)
        ranks[np.argsort(x, kind="mergesort")] = (np.arange(n, dtype=np.float64) + 0.5) / max(1, n)
        x_u = ranks - 0.5

        rng = np.random.default_rng(seed)
        real_flat, real_top3, top_freqs = self._spectral_metrics(x_u)
        nf, nt = [], []
        for _ in range(n_shuffles):
            f_s, t_s, _ = self._spectral_metrics(rng.permutation(x_u))
            nf.append(f_s)
            nt.append(t_s)

        z_flat = (float(np.mean(nf)) - real_flat) / (float(np.std(nf)) + 1e-9)
        z_top3 = (real_top3 - float(np.mean(nt))) / (float(np.std(nt)) + 1e-9)
        max_z = max(z_flat, z_top3)
        return {
            "spectral_flatness_real": round(real_flat, 5),
            "spectral_flatness_null_mean": round(float(np.mean(nf)), 5),
            "z_flatness": round(z_flat, 2),
            "top3_energy_real": round(real_top3, 5),
            "top3_energy_null_mean": round(float(np.mean(nt)), 5),
            "z_top3_sparsity": round(z_top3, 2),
            "max_z": round(max_z, 2),
            "dominant_dual_freqs": [round(f, 6) for f in top_freqs],
            "detected": bool(max_z >= self.z_threshold),
        }

    # --- Channel 4: Mobius-Invariant Continued-Fraction / Quantization Comb ---
    def scan_cf_quantization(
        self, x: np.ndarray, *, max_terms: int = 8, seed: int = 44
    ) -> Dict[str, Any]:
        vals = np.abs(np.asarray(x, dtype=np.float64).ravel())
        vals = vals[np.isfinite(vals) & (vals > 1e-12)]
        if len(vals) < 16:
            return {"n_ratios": int(len(vals)), "detected": False, "z_khinchin": 0.0}

        def cf_stats(arr: np.ndarray) -> Tuple[float, float, int]:
            med = float(np.median(arr))
            if med <= 1e-12:
                return 2.6855, 0.585, 0
            ratios = arr / med
            pqs: List[int] = []
            short_term = 0
            n_tested = 0
            for r in ratios[:400]:
                frac = r - math.floor(r)
                local = []
                for _ in range(max_terms):
                    if frac < 1e-7:
                        break
                    inv = 1.0 / frac
                    a = int(math.floor(inv))
                    if a <= 0 or a > 10000:
                        break
                    local.append(a)
                    frac = inv - a
                n_tested += 1
                if len(local) < 4:
                    short_term += 1
                else:
                    pqs.extend(local)
            gmean = math.exp(float(np.mean(np.log(np.asarray(pqs, dtype=np.float64))))) if pqs else 1.0
            return gmean, short_term / max(1, n_tested), n_tested

        real_k, real_short, n_tested = cf_stats(vals)
        # Compare against smooth continuous jittered baseline (same distribution scale, no rounding)
        rng = np.random.default_rng(seed)
        null_k, null_short = [], []
        sd_scale = float(np.std(vals)) * 1e-3 + 1e-9
        for _ in range(16):
            jittered = np.abs(vals + rng.normal(0.0, sd_scale, size=len(vals)))
            jk, js, _ = cf_stats(jittered)
            null_k.append(jk)
            null_short.append(js)

        z_k = (float(np.mean(null_k)) - real_k) / (float(np.std(null_k)) + 0.08)
        z_short = (real_short - float(np.mean(null_short))) / (float(np.std(null_short)) + 0.02)
        max_z = max(z_k, z_short)
        return {
            "n_ratios": int(n_tested),
            "khinchin_gmean": round(real_k, 4),
            "khinchin_random_K0": 2.6855,
            "short_cf_termination_frac": round(real_short, 4),
            "z_khinchin": round(z_k, 2),
            "z_short_termination": round(z_short, 2),
            "max_z": round(max_z, 2),
            "detected": bool(max_z >= self.z_threshold),
        }

    # --- Unified Detection Entry Point ---
    def detect(
        self,
        x: Optional[np.ndarray] = None,
        *,
        bits: Optional[str] = None,
        n_shuffles: int = 32,
        seed: int = 42,
    ) -> CrossRepresentationReport:
        """Run all 4 channels and return a unified `CrossRepresentationReport`."""
        xa = np.asarray(x, dtype=np.float64).ravel() if x is not None else None
        if bits is None:
            if xa is None or len(xa) == 0:
                return CrossRepresentationReport(
                    detected=False,
                    winning_channel="none",
                    confidence_z=0.0,
                    kraft_p_bound=1.0,
                    summary="Empty input.",
                    digit_comb=DigitCombHit(),
                )
            med = float(np.median(xa))
            bits = "".join("1" if v >= med else "0" for v in xa)

        c1 = self.scan_digits(bits)
        c2 = self.scan_ordinal_dynamical(xa, n_shuffles=n_shuffles, seed=seed) if xa is not None and len(xa) >= 32 else None
        c3 = self.scan_dual_spectral(xa, n_shuffles=n_shuffles, seed=seed + 1) if xa is not None and len(xa) >= 32 else None
        c4 = self.scan_cf_quantization(xa, seed=seed + 2) if xa is not None and len(xa) >= 16 else None

        candidates: List[Tuple[str, float, float, bool]] = []
        if c1.detected:
            z1 = math.sqrt(max(0.0, -2.0 * math.log(max(c1.kraft_p_bound, 1e-300))))
            candidates.append(("digit_comb", z1, c1.kraft_p_bound, True))
        if c2 is not None and c2["detected"]:
            candidates.append(("ordinal_dynamical_comb", float(c2["max_z"]), 1.0, True))
        if c3 is not None and c3["detected"]:
            candidates.append(("dual_spectral_sparsity_comb", float(c3["max_z"]), 1.0, True))
        if c4 is not None and c4["detected"]:
            candidates.append(("cf_quantization_comb", float(c4["max_z"]), 1.0, True))

        dom_freqs = list(c3["dominant_dual_freqs"]) if c3 is not None else []

        if candidates:
            candidates.sort(key=lambda t: t[1], reverse=True)
            win_ch, win_z, win_p, _ = candidates[0]
            return CrossRepresentationReport(
                detected=True,
                winning_channel=win_ch,
                confidence_z=win_z,
                kraft_p_bound=win_p,
                summary=f"Cross-representation signal detected via {win_ch} (z={win_z:.2f}, kraft_p={win_p:.2e}).",
                digit_comb=c1,
                ordinal_dynamical=c2,
                dual_spectral=c3,
                cf_quantization=c4,
                dominant_dual_freqs=dom_freqs,
            )

        best_z = max(
            0.0,
            float(c2["max_z"]) if c2 is not None else 0.0,
            float(c3["max_z"]) if c3 is not None else 0.0,
            float(c4["max_z"]) if c4 is not None else 0.0,
        )
        return CrossRepresentationReport(
            detected=False,
            winning_channel="none",
            confidence_z=best_z,
            kraft_p_bound=c1.kraft_p_bound,
            summary=f"No statistically significant cross-representation signal (max_z={best_z:.2f} < {self.z_threshold:.1f}).",
            digit_comb=c1,
            ordinal_dynamical=c2,
            dual_spectral=c3,
            cf_quantization=c4,
            dominant_dual_freqs=dom_freqs,
        )


# ============================================================================
# CUSTOM SAN PRIMITIVE & DROP-IN H-ASA PILLAR
# ============================================================================
def cross_representation_primitive(
    x: np.ndarray,
    *,
    mode: str = "dual_phase_sin",
    freq: float = math.pi,
    scale: float = 1.0,
) -> np.ndarray:
    """Stateless custom SAN primitive mapping native coordinate `x` into a dual
    representation coordinate:
      - `dual_phase_sin` / `dual_phase_cos`: phase projection `sin/cos(2*pi*freq*scale*x)`
      - `fractional_shift`: irrational circle shift `frac(freq * x) - 0.5`
      - `cf_reciprocal_part`: bounded first continued-fraction residual `1 / (1 + |frac(scale*x)|)`
    """
    arr = np.asarray(x, dtype=np.float64)
    if mode == "dual_phase_sin":
        return np.sin(2.0 * math.pi * float(freq) * float(scale) * arr)
    if mode == "dual_phase_cos":
        return np.cos(2.0 * math.pi * float(freq) * float(scale) * arr)
    if mode == "fractional_shift":
        return np.mod(float(freq) * float(scale) * arr, 1.0) - 0.5
    if mode == "cf_reciprocal_part":
        f = np.mod(np.abs(float(scale) * arr), 1.0)
        return 1.0 / (1.0 + f)
    raise ValueError(f"Unknown cross_representation_primitive mode: {mode!r}")


def build_cross_representation_pillar(
    X_train: np.ndarray,
    y_train: np.ndarray,
    X_screen: np.ndarray,
    y_screen: np.ndarray,
    *,
    name: str = "CrossRepresentation_DualBasis_Pillar",
    z_threshold: float = 4.0,
    alpha_grid: Sequence[float] = (1e-3, 1e-2, 1e-1, 1.0, 10.0),
    min_screen_r2: float = 0.05,
    seed: int = 42,
) -> ExternalEKIPillar:
    """Build a GIGO-safe `ExternalEKIPillar` for `HASAOrchestrator` powered by
    `CrossRepresentationDetector` and `cross_representation_primitive`.

    Fits strictly on `(X_train, y_train)`, selects dual-basis frequencies from
    `X_train` sorted by each coordinate (no target leakage from `val_screen` or
    `val_confirm`!), validates strictly on `(X_screen, y_screen)`, and abstains
    to constant `y_mean` on pure noise.
    """
    Xtr = np.atleast_2d(np.asarray(X_train, dtype=np.float64))
    ytr = np.asarray(y_train, dtype=np.float64).ravel()
    Xsc = np.atleast_2d(np.asarray(X_screen, dtype=np.float64))
    ysc = np.asarray(y_screen, dtype=np.float64).ravel()
    y_mean = float(np.mean(ytr))
    d = Xtr.shape[1]

    detector = CrossRepresentationDetector(bank_bits=4096, z_threshold=z_threshold)

    # Probe each input axis j: sort y_train along X_train[:, j] and detect dual-basis signal!
    selected_specs: List[Tuple[int, float, float, float]] = []  # (col, omega, x_min, x_span)
    detected_reports: Dict[int, str] = {}
    for j in range(d):
        xj = Xtr[:, j]
        x_min = float(np.min(xj))
        x_span = float(np.max(xj) - x_min)
        if x_span <= 1e-12:
            continue
        order = np.argsort(xj, kind="mergesort")
        y_sorted = ytr[order]
        rep = detector.detect(y_sorted, n_shuffles=24, seed=seed + j)
        if rep.detected:
            detected_reports[j] = rep.winning_channel
            # Estimate dominant frequencies directly in actual X[:, j] coordinate space
            # via non-uniform Lomb-Scargle-style DFT projection on normalized u in [0, 1]
            u = (xj - x_min) / x_span
            yc = ytr - y_mean
            # Candidate frequencies from both detected spectral bins & canonical constants
            cand_freqs = set()
            for f_idx in rep.dominant_dual_freqs:
                # f_idx is cycles per sample; across n samples that is f_idx * n cycles per span!
                cand_freqs.add(max(0.25, f_idx * len(ytr)))
            for f_grid in (0.5, 1.0, 1.5, 2.0, 3.0, 4.0, 5.0, math.pi, math.sqrt(2.0)):
                cand_freqs.add(float(f_grid))
            # Pick top-2 frequencies by train correlation with y_train
            scored: List[Tuple[float, float]] = []
            for fq in cand_freqs:
                s_col = np.sin(2.0 * math.pi * fq * u)
                c_col = np.cos(2.0 * math.pi * fq * u)
                proj = (float(np.dot(yc, s_col)) ** 2 + float(np.dot(yc, c_col)) ** 2) / (
                    float(np.sum(yc * yc)) * len(ytr) + 1e-12
                )
                scored.append((proj, fq))
            scored.sort(key=lambda t: t[0], reverse=True)
            for _, fq in scored[:2]:
                selected_specs.append((j, fq, x_min, x_span))

    # Strict GIGO abstention if no dual-representation signal detected!
    if not selected_specs:
        return ExternalEKIPillar(
            name=name,
            predictor_fn=lambda X_in, m=y_mean: np.full(len(np.atleast_2d(X_in)), m, dtype=np.float64),
            n_params=1,
            struct_bits=2.0,
            provenance={"gigo_abstained": True, "detected_axes": {}},
        )

    def _featurize(X_in: np.ndarray) -> np.ndarray:
        Xa = np.atleast_2d(np.asarray(X_in, dtype=np.float64))
        cols = []
        for col, fq, xmin, xspan in selected_specs:
            u = (Xa[:, col] - xmin) / xspan
            cols.append(cross_representation_primitive(u, mode="dual_phase_sin", freq=fq))
            cols.append(cross_representation_primitive(u, mode="dual_phase_cos", freq=fq))
            cols.append(cross_representation_primitive(u, mode="fractional_shift", freq=fq))
        cols.append(np.ones(len(Xa), dtype=np.float64))
        return np.column_stack(cols)

    Phi_tr = _featurize(Xtr)
    Phi_sc = _featurize(Xsc)
    p_dim = Phi_tr.shape[1]

    null_mse = float(np.mean((ysc - y_mean) ** 2))
    best_mse = null_mse * (1.0 - float(min_screen_r2))
    best_w: Optional[np.ndarray] = None
    best_alpha = float("inf")
    I_reg = np.eye(p_dim, dtype=np.float64)
    I_reg[-1, -1] = 1e-8

    for a in alpha_grid:
        w = np.linalg.solve(Phi_tr.T @ Phi_tr + float(a) * I_reg, Phi_tr.T @ ytr)
        mse_sc = float(np.mean((ysc - Phi_sc @ w) ** 2))
        if mse_sc < best_mse - 1e-9:
            best_mse = mse_sc
            best_w = w
            best_alpha = float(a)

    if best_w is None:
        return ExternalEKIPillar(
            name=name,
            predictor_fn=lambda X_in, m=y_mean: np.full(len(np.atleast_2d(X_in)), m, dtype=np.float64),
            n_params=1,
            struct_bits=2.0,
            provenance={"gigo_abstained": False, "screen_abstained": True, "detected_axes": detected_reports},
        )

    w_frozen = best_w.copy()
    return ExternalEKIPillar(
        name=name,
        predictor_fn=lambda X_in, wf=w_frozen, feat=_featurize: feat(X_in) @ wf,
        n_params=int(p_dim),
        struct_bits=float(6.0 * len(selected_specs)),
        provenance={
            "gigo_abstained": False,
            "detected_axes": detected_reports,
            "n_dual_specs": len(selected_specs),
            "selected_ridge_alpha": best_alpha,
        },
    )


__all__ = [
    "CrossRepresentationDetector",
    "CrossRepresentationReport",
    "DigitCombHit",
    "build_cross_representation_pillar",
    "build_default_constant_bank",
    "cross_representation_primitive",
]
