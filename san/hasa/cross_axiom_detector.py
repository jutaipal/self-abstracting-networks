"""Generalized Cross-Representation Signal Detector & Custom SAN Primitive.

Detects whether an observed numeric or binary stream that appears unstructured
in its native coordinate representation (Representation A) is actually derived
from a low-information abstraction in a dual representation (Representation B:
MDL-ordered geometric constants, algebraic roots, transcendentals, periodic
continued fractions, canonical low-K symbolic sequences, irrational phase
rotations, warped deterministic maps, sparse dual/Fourier bases, or quantized
continued-fraction ratios) — WITHOUT knowing the coordinate frame, scale, sign,
stride, or starting offset.

Five diagnostic channels with different reference distributions:
  1. `digit_comb`: Kraft-weighted MDL-enumerated generator bank (37
     integer-precision generators sorted by ascending program complexity:
     sqrt(2), pi, phi, e, ln(2), sqrt(3), Thue-Morse, Fibonacci Sturmian word,
     Champernowne base-2, all non-square sqrt(n) for n <= 24, cbrt(2..5),
     1/pi, 1/e, ln(3), zeta(2)=pi^2/6, periodic continued fractions [0;a,b],
     plus user-extensible `extra_constants`). Scored with exact prefix-free
     Elias-gamma MDL prior so:
       sum_{g, s, inv, k0, q} 2^(-L_prior) <= 1,
       p_MDL <= 2^(-(L_match - L_prior))   (exact Kraft/Ville guarantee!).
  2. `ordinal_dynamical_comb`: Coordinate-warp-invariant (`x -> h(x)`) and
     offset-invariant (`k0` arbitrary, even `10^61`) Bandt-Pompe ordinal
     permutation entropy (`m=4, 5`) + Sturmian 8-mer collapse vs. matched
     in-sample permutation null.
  3. `dual_spectral_sparsity_comb`: Generalized dual-basis compression check
     (rank-normalized FFT spectral flatness / Wiener entropy & top-k energy
     concentration vs. matched in-sample permutation null).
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
# PREFIX-FREE ELIAS-GAMMA CODE LENGTH (EXACT KRAFT SUM = 1 OVER N >= 1)
# ============================================================================
def elias_gamma_bits(n: int) -> int:
    """Exact prefix-free Elias-gamma bit length for positive integer n >= 1:
    `L_gamma(n) = 2 * floor(log2(n)) + 1`. Satisfies sum_{n>=1} 2^(-L(n)) = 1."""
    if n < 1:
        raise ValueError(f"elias_gamma_bits requires n >= 1, got {n}")
    return 2 * (n.bit_length() - 1) + 1


# ============================================================================
# EXACT INTEGER HIGH-PRECISION MDL GENERATOR BANK (ZERO FLOATING-POINT DRIFT)
# ============================================================================
def _isqrt_bits(radicand: int, n_bits: int) -> str:
    scaled = radicand << (2 * n_bits)
    root = math.isqrt(scaled)
    int_part = math.isqrt(radicand)
    frac = root - (int_part << n_bits)
    return format(frac, f"0{n_bits}b")


def _icbrt_bits(radicand: int, n_bits: int) -> str:
    """Exact fractional binary bits of cbrt(radicand) via integer Newton method."""
    target = radicand << (3 * n_bits)
    # Initial upper estimate using bit length
    x = 1 << ((target.bit_length() + 2) // 3)
    while True:
        x_next = (2 * x + target // (x * x)) // 3
        if x_next >= x:
            break
        x = x_next
    while (x + 1) ** 3 <= target:
        x += 1
    while x ** 3 > target:
        x -= 1
    int_part = 0
    while (int_part + 1) ** 3 <= radicand:
        int_part += 1
    frac = x - (int_part << n_bits)
    return format(frac, f"0{n_bits}b")


def _pi_scaled(n_bits: int, extra: int = 64) -> int:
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

    return 4 * (4 * arccot(5) - arccot(239))


def _pi_bits(n_bits: int) -> str:
    extra = 64
    pi_s = _pi_scaled(n_bits, extra)
    frac = pi_s - (3 << (n_bits + extra))
    return format(frac >> extra, f"0{n_bits}b")


def _inv_pi_bits(n_bits: int) -> str:
    extra = 64
    pi_s = _pi_scaled(n_bits, extra)
    # 1/pi scaled by 2^(n_bits + extra): (2^(2*(n_bits+extra))) // pi_s
    inv_s = (1 << (2 * (n_bits + extra))) // pi_s
    return format(inv_s >> extra, f"0{n_bits}b")


def _zeta2_bits(n_bits: int) -> str:
    """Exact fractional binary bits of zeta(2) = pi^2 / 6 (integer part = 1)."""
    extra = 64
    pi_s = _pi_scaled(n_bits, extra)
    z2_s = (pi_s * pi_s) // (6 << (n_bits + extra))
    frac = z2_s - (1 << (n_bits + extra))
    return format(frac >> extra, f"0{n_bits}b")


def _e_scaled(n_bits: int, extra: int = 64) -> int:
    scale = 1 << (n_bits + extra)
    total = scale
    term = scale
    k = 1
    while term > 0:
        term //= k
        total += term
        k += 1
    return total


def _e_bits(n_bits: int) -> str:
    extra = 64
    e_s = _e_scaled(n_bits, extra)
    frac = e_s - (2 << (n_bits + extra))
    return format(frac >> extra, f"0{n_bits}b")


def _inv_e_bits(n_bits: int) -> str:
    extra = 64
    e_s = _e_scaled(n_bits, extra)
    inv_s = (1 << (2 * (n_bits + extra))) // e_s
    return format(inv_s >> extra, f"0{n_bits}b")


def _ln_small_int_bits(m: int, n_bits: int) -> str:
    """Exact fractional binary bits of ln(m) using atanh series:
    ln(m) = 2 * sum_{k>=0} ((m-1)/(m+1))^(2k+1) / (2k+1)."""
    extra = 64
    scale = 1 << (n_bits + extra)
    num = m - 1
    den = m + 1
    num2 = num * num
    den2 = den * den
    term = (scale * num) // den
    total = 0
    k = 0
    while term > 0:
        total += term // (2 * k + 1)
        term = (term * num2) // den2
        k += 1
    val = 2 * total
    int_part = val >> (n_bits + extra)
    frac = val - (int_part << (n_bits + extra))
    return format(frac >> extra, f"0{n_bits}b")


def _periodic_cf_bits(a: int, b: int, n_bits: int) -> str:
    """Exact fractional binary bits of x = [0; a, b, a, b, ...] in (0, 1).
    Satisfies b*x^2 + a*b*x - b = 0 -> x = (-a*b + sqrt((a*b)^2 + 4*a*b)) / (2*a)?
    Exact derivation: x = 1 / (a + 1 / (b + x)) = (b + x) / (a*b + a*x + 1),
    so a*x^2 + a*b*x - b = 0  =>  x = (-a*b + sqrt(a^2*b^2 + 4*a*b)) / (2*a)."""
    extra = 64
    disc = a * a * b * b + 4 * a * b
    # sqrt(disc) * 2^(n_bits + extra)
    root = math.isqrt(disc << (2 * (n_bits + extra)))
    num = root - ((a * b) << (n_bits + extra))
    val = num // (2 * a)
    return format(val >> extra, f"0{n_bits}b")


def _thue_morse_bits(n_bits: int) -> str:
    """Canonical low-K Thue-Morse sequence: parity of popcount(n)."""
    return "".join("1" if (i.bit_count() & 1) else "0" for i in range(n_bits))


def _fibonacci_word_bits(n_bits: int) -> str:
    """Canonical Fibonacci Sturmian word (0 -> 01, 1 -> 0)."""
    a, b = "0", "01"
    while len(b) < n_bits:
        a, b = b, b + a
    return b[:n_bits]


def _champernowne2_bits(n_bits: int) -> str:
    """Canonical base-2 Champernowne sequence: 1, 10, 11, 100, 101, ..."""
    parts: List[str] = []
    total = 0
    k = 1
    while total < n_bits:
        s = format(k, "b")
        parts.append(s)
        total += len(s)
        k += 1
    return "".join(parts)[:n_bits]


@dataclass(frozen=True)
class MDLGeneratorEntry:
    name: str
    mdl_rank: int
    prior_bits: int
    family: str
    bits: str


def build_mdl_constant_bank(n_bits: int = 8192) -> List[MDLGeneratorEntry]:
    """Enumerate 37 canonical low-Kolmogorov mathematical constants & sequences
    ordered by ascending intrinsic MDL program complexity, with exact prefix-free
    Elias-gamma prior lengths `L(g) = elias_gamma_bits(rank)` (Kraft sum <= 1).
    """
    sqrt5 = _isqrt_bits(5, n_bits + 1)
    phi_frac = ("1" + sqrt5[:-1])[:n_bits]

    ordered_specs: List[Tuple[str, str, str]] = [
        # Tier 1: Shortest fundamental constants & universal symbolic words
        ("sqrt2", "algebraic_root", _isqrt_bits(2, n_bits)),
        ("pi", "transcendental", _pi_bits(n_bits)),
        ("phi", "algebraic_root", phi_frac),
        ("e", "transcendental", _e_bits(n_bits)),
        ("ln2", "transcendental", _ln_small_int_bits(2, n_bits)),
        ("sqrt3", "algebraic_root", _isqrt_bits(3, n_bits)),
        ("thue_morse", "symbolic_low_k", _thue_morse_bits(n_bits)),
        ("fibonacci_word", "symbolic_low_k", _fibonacci_word_bits(n_bits)),
        ("champernowne2", "symbolic_low_k", _champernowne2_bits(n_bits)),
        # Tier 2: Derived transcendentals & cube roots
        ("inv_pi", "transcendental", _inv_pi_bits(n_bits)),
        ("inv_e", "transcendental", _inv_e_bits(n_bits)),
        ("ln3", "transcendental", _ln_small_int_bits(3, n_bits)),
        ("zeta2", "transcendental", _zeta2_bits(n_bits)),
        ("cbrt2", "algebraic_root", _icbrt_bits(2, n_bits)),
        ("cbrt3", "algebraic_root", _icbrt_bits(3, n_bits)),
        ("cbrt5", "algebraic_root", _icbrt_bits(5, n_bits)),
        # Tier 3: Periodic continued fractions [0; a, b, a, b, ...]
        ("cf_1_2", "periodic_cf", _periodic_cf_bits(1, 2, n_bits)),
        ("cf_2_3", "periodic_cf", _periodic_cf_bits(2, 3, n_bits)),
        ("cf_1_3", "periodic_cf", _periodic_cf_bits(1, 3, n_bits)),
    ]

    # Tier 4: All remaining non-square integer square roots sqrt(n), 5 <= n <= 24
    squares = {1, 4, 9, 16, 25}
    for n in range(5, 25):
        if n not in squares:
            ordered_specs.append((f"sqrt{n}", "algebraic_root", _isqrt_bits(n, n_bits)))

    entries: List[MDLGeneratorEntry] = []
    for rank, (name, fam, bits) in enumerate(ordered_specs, start=1):
        entries.append(
            MDLGeneratorEntry(
                name=name,
                mdl_rank=rank,
                prior_bits=elias_gamma_bits(rank),
                family=fam,
                bits=bits,
            )
        )
    return entries


def build_default_constant_bank(n_bits: int = 8192) -> Dict[str, str]:
    """Convenience dict `{name: bits}` for the full MDL-enumerated constant bank."""
    return {e.name: e.bits for e in build_mdl_constant_bank(n_bits)}


# ============================================================================
# TYPED REPORTS
# ============================================================================
@dataclass
class DigitCombHit:
    constant: str = "none"
    family: str = "none"
    mdl_rank: int = 0
    stride: int = 1
    inverted: bool = False
    offset: int = -1
    query_pos: int = 0
    matched_bits: int = 0
    prior_bits: float = 0.0
    mdl_gain_bits: float = 0.0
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
    graph_origin: Optional[Dict[str, Any]] = None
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
            "graph_origin": self.graph_origin,
            "dominant_dual_freqs": list(self.dominant_dual_freqs),
        }


# ============================================================================
# GENERALIZED 5-CHANNEL CROSS-REPRESENTATION SIGNAL DETECTOR
# ============================================================================
class CrossRepresentationDetector:
    """Coordinate-frame-invariant detector of signal from another representation.

    Channel 1 uses a Kraft-weighted MDL-enumerated generator bank (37 canonical
    constants/sequences + optional `extra_constants`) with exact prefix-free
    Elias-gamma priors over `(generator, stride, polarity, offset, query_pos)`,
    so simpler constants (`sqrt2`, `pi`, `phi`, `e`) and earlier offsets
    automatically pay strictly fewer prior bits while maintaining the exact
    universal Kraft false-positive bound `p_MDL <= 2^(-(L_match - L_prior))`.
    """

    def __init__(
        self,
        *,
        bank_bits: int = 8192,
        strides: Tuple[int, ...] = (1, 2, 3, 4, 5, 8),
        probe_len: int = 24,
        kraft_p_threshold: float = 1e-4,
        z_threshold: float = 4.0,
        extra_constants: Optional[Mapping[str, str]] = None,
    ) -> None:
        self.bank_bits = int(bank_bits)
        self.strides = tuple(int(s) for s in strides)
        self.probe_len = int(probe_len)
        self.kraft_p_threshold = float(kraft_p_threshold)
        self.z_threshold = float(z_threshold)

        self.mdl_entries: List[MDLGeneratorEntry] = build_mdl_constant_bank(self.bank_bits)
        if extra_constants:
            next_rank = len(self.mdl_entries) + 1
            for k, v in extra_constants.items():
                self.mdl_entries.append(
                    MDLGeneratorEntry(
                        name=str(k),
                        mdl_rank=next_rank,
                        prior_bits=elias_gamma_bits(next_rank),
                        family="custom",
                        bits=str(v),
                    )
                )
                next_rank += 1

        self.bank: Dict[str, str] = {e.name: e.bits for e in self.mdl_entries}
        self._entry_by_name: Dict[str, MDLGeneratorEntry] = {e.name: e for e in self.mdl_entries}
        self.generator_kraft_sum: float = sum(2.0 ** (-e.prior_bits) for e in self.mdl_entries)

        self._index: Dict[int, List[Tuple[str, int, int, bool, int]]] = {}
        self._sequences: Dict[Tuple[str, int, int, bool], str] = {}
        self.total_teeth = 0
        self._build_digit_index()

    def _build_digit_index(self) -> None:
        L = self.probe_len
        mask = (1 << L) - 1
        for entry in self.mdl_entries:
            cname = entry.name
            bits = entry.bits
            for s in self.strides:
                for phase in range(s):
                    strided = bits[phase::s]
                    if len(strided) < L + 8:
                        continue
                    for inv in (False, True):
                        seq = (
                            strided.translate(str.maketrans("01", "10"))
                            if inv
                            else strided
                        )
                        self._sequences[(cname, s, phase, inv)] = seq
                        val = int(seq[:L], 2)
                        self._index.setdefault(val, []).append((cname, s, phase, inv, 0))
                        n_pos = len(seq) - L + 1
                        self.total_teeth += n_pos
                        for pos in range(1, n_pos):
                            val = ((val << 1) & mask) | (1 if seq[pos + L - 1] == "1" else 0)
                            self._index.setdefault(val, []).append((cname, s, phase, inv, pos))

    # --- Channel 1: Kraft-Weighted MDL Multi-Constant & Stride Digit Comb ---
    def scan_digits(self, bits: str) -> DigitCombHit:
        L = self.probe_len
        if len(bits) < L:
            return DigitCombHit()
        mask = (1 << L) - 1
        best = DigitCombHit()
        n_queries = min(len(bits) - L + 1, 256)

        val = int(bits[:L], 2)
        for q in range(n_queries):
            if q > 0:
                val = ((val << 1) & mask) | (1 if bits[q + L - 1] == "1" else 0)
            hits = self._index.get(val)
            if not hits:
                continue
            l_q = elias_gamma_bits(q + 1)
            for cname, s, phase, inv, pos in hits:
                seq = self._sequences[(cname, s, phase, inv)]
                max_ext = min(len(bits) - q, len(seq) - pos)
                mlen = L
                while mlen < max_ext and bits[q + mlen] == seq[pos + mlen]:
                    mlen += 1
                entry = self._entry_by_name[cname]
                # Exact prefix-free Kraft prior over (generator, stride, phase, polarity, pos, q):
                #   phase in [0, s) costs log2(s) bits -> sum_{phase=0}^{s-1} 2^(-log2(s)) = 1!
                #   => total Kraft sum over ALL hypotheses remains strictly <= 1!
                prior_bits = float(
                    entry.prior_bits
                    + elias_gamma_bits(s)
                    + math.log2(s)
                    + 1  # polarity bit
                    + elias_gamma_bits(pos + 1)
                    + l_q
                )
                mdl_gain = float(mlen) - prior_bits
                p_bound = 1.0 if mdl_gain <= 0.0 else (2.0 ** (-mdl_gain))
                if mdl_gain > best.mdl_gain_bits or (
                    best.matched_bits == 0 and mlen > best.matched_bits
                ):
                    best = DigitCombHit(
                        constant=cname,
                        family=entry.family,
                        mdl_rank=entry.mdl_rank,
                        stride=s,
                        inverted=inv,
                        offset=phase + pos * s,
                        query_pos=q,
                        matched_bits=mlen,
                        prior_bits=round(prior_bits, 2),
                        mdl_gain_bits=round(mdl_gain, 2),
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
        xc = x - float(np.mean(x))
        if float(np.std(xc)) <= 1e-12 or len(xc) < 16:
            return 1.0, 0.0, []
        spec = np.abs(np.fft.rfft(xc))[1:] ** 2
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
        self, x: np.ndarray, *, n_shuffles: int = 48, seed: int = 43
    ) -> Dict[str, Any]:
        x = np.asarray(x, dtype=np.float64).ravel()
        n = len(x)
        # Midranks prevent ties encoding the position of each sample.
        _, inverse, counts = np.unique(x, return_inverse=True, return_counts=True)
        ranks = (counts.cumsum() - 0.5 * counts) / max(1,n)
        x_u = ranks[inverse] - 0.5

        rng = np.random.default_rng(seed)
        real_flat, real_top3, top_freqs = self._spectral_metrics(x_u)
        nf, nt = [], []
        for _ in range(n_shuffles):
            f_s, t_s, _ = self._spectral_metrics(rng.permutation(x_u))
            nf.append(f_s)
            nt.append(t_s)

        def robust_sd(arr: List[float]) -> float:
            a = np.asarray(arr, dtype=np.float64)
            iqr_sd = float(np.percentile(a, 75) - np.percentile(a, 25)) / 1.349
            return max(float(np.std(a)), iqr_sd, 1e-9)

        z_flat = (float(np.mean(nf)) - real_flat) / robust_sd(nf)
        z_top3 = (real_top3 - float(np.mean(nt))) / robust_sd(nt)
        emp_beat_flat = real_flat < float(np.min(nf))
        emp_beat_top3 = real_top3 > float(np.max(nt))
        max_z = max(z_flat, z_top3)
        # Require BOTH high z-score AND beating every single permutation null draw
        # (prevents extreme-value false positives on right-skewed max-FFT statistics!)
        eff_thresh = max(self.z_threshold, 4.5)
        detected = bool(
            (z_flat >= eff_thresh and emp_beat_flat)
            or (z_top3 >= eff_thresh and emp_beat_top3)
        )
        return {
            "spectral_flatness_real": round(real_flat, 5),
            "spectral_flatness_null_mean": round(float(np.mean(nf)), 5),
            "z_flatness": round(z_flat, 2),
            "top3_energy_real": round(real_top3, 5),
            "top3_energy_null_mean": round(float(np.mean(nt)), 5),
            "z_top3_sparsity": round(z_top3, 2),
            "max_z": round(max_z, 2),
            "dominant_dual_freqs": [round(f, 6) for f in top_freqs],
            "detected": detected,
        }

    # --- Channel 5 (REVERSE): Graph-Origin Small-Scale Detector ---
    def scan_graph_origin(
        self, x: np.ndarray, *, n_shuffles: int = 32, seed: int = 45
    ) -> Dict[str, Any]:
        """Report spacing morphology separately from evidence for incidence.
        Scalar spacings alone cannot identify a graph. Retain both original
        diagnostics and require replication across populated lattice cells
        before reporting a candidate lattice. No scalar graph attribution.
        """
        arr = np.asarray(x, dtype=np.float64).ravel()
        arr = arr[np.isfinite(arr)]
        n = len(arr)
        if n < 24:
            return {"n_samples": int(n), "detected": False, "max_z": 0.0,
                    "graph_identified": False, "pattern_candidate": False,
                    "z_lattice_comb": 0.0, "z_ultrametric_collapse": 0.0}

        rng = np.random.default_rng(seed)

        # 1. Pairwise-spacing comb via characteristic function |mean(exp(i*w*x))|
        #    On a discrete lattice x_k = b + m_k * Delta_0 (+ tiny noise),
        #    |mean(exp(2*pi*i*x / Delta_0))| spikes sharply near 1.0!
        sd = float(np.std(arr))
        if sd <= 1e-12:
            return {"n_samples": int(n), "detected": False, "max_z": 0.0,
                    "graph_identified": False, "pattern_candidate": False,
                    "z_lattice_comb": 0.0, "z_ultrametric_collapse": 0.0}
        xn = (arr - float(np.mean(arr))) / sd

        # Scan candidate normalized lattice frequencies f in [1.5, 12.0] cycles/sigma
        f_grid = np.linspace(1.5, 12.0, 220)
        phases = 2.0 * math.pi * np.outer(xn, f_grid)
        cf_mag = np.abs(np.mean(np.exp(1j * phases), axis=0))
        real_lattice_peak = float(np.max(cf_mag))
        best_f = float(f_grid[int(np.argmax(cf_mag))])

        # Calibrate against matched-envelope smooth KDE null (Silverman bandwidth
        # blurs discrete lattice teeth while preserving skewed/heavy-tailed envelopes
        # like exponential decay. The bandwidth floor can still flatten sharp peaks.)
        iqr_sd = float(np.percentile(xn, 75) - np.percentile(xn, 25)) / 1.349
        scale_est = min(1.0, iqr_sd) if iqr_sd > 1e-6 else 1.0
        bw = max(0.28, 1.06 * scale_est * (n ** (-0.2)))
        null_peaks = []
        for _ in range(n_shuffles):
            x_smooth = rng.choice(xn, size=n, replace=True) + rng.normal(0.0, bw, size=n)
            x_smooth = (x_smooth - float(np.mean(x_smooth))) / (float(np.std(x_smooth)) + 1e-9)
            p_s = 2.0 * math.pi * np.outer(x_smooth, f_grid)
            null_peaks.append(float(np.max(np.abs(np.mean(np.exp(1j * p_s), axis=0)))))

        z_lattice = (real_lattice_peak - float(np.mean(null_peaks))) / (float(np.std(null_peaks)) + 1e-6)
        beat_lattice = real_lattice_peak > float(np.max(null_peaks))

        # 2. 1D Ultrametric / Cluster-Gap Defect on sampled triplets
        #    Compare against matched-envelope smooth KDE null (not Gaussian!) so
        #    exponential/skewed distributions do not trigger false ultrametric hits,
        #    while genuinely discrete multi-level tree clusters collapse strongly!
        def ultra_defect(v: np.ndarray, rgen: np.random.Generator) -> float:
            idx = rgen.integers(0, len(v), size=(250, 3))
            a = v[idx[:, 0]]
            b = v[idx[:, 1]]
            c = v[idx[:, 2]]
            d1 = np.abs(a - b)
            d2 = np.abs(b - c)
            d3 = np.abs(a - c)
            ds = np.sort(np.column_stack([d1, d2, d3]), axis=1)
            valid = ds[:, 2] > 1e-12
            if not np.any(valid):
                return 0.5
            return float(np.mean((ds[valid, 2] - ds[valid, 1]) / ds[valid, 2]))

        real_ultra = ultra_defect(xn, np.random.default_rng(seed + 101))
        null_ultra = []
        for k in range(n_shuffles):
            x_sm = rng.choice(xn, size=n, replace=True) + rng.normal(0.0, bw, size=n)
            null_ultra.append(ultra_defect(x_sm, np.random.default_rng(seed + 200 + k)))
        z_ultra = (float(np.mean(null_ultra)) - real_ultra) / (float(np.std(null_ultra)) + 1e-6)
        beat_ultra = real_ultra < float(np.min(null_ultra))

        max_z = max(z_lattice, z_ultra)
        eff_thresh = max(self.z_threshold, 4.5)
        detected = bool(
            (z_lattice >= eff_thresh and beat_lattice and real_lattice_peak > 0.35)
            or (z_ultra >= eff_thresh and beat_ultra and real_ultra < 0.16)
        )
        # A single dense peak can give a large characteristic function.
        # Fit one phase/step on a split, then require coherence in four
        # separately populated cells on unseen points. This is an effect
        # filter, not a calibrated p-value or proof of discrete ontology.
        a,b = np.array_split(np.random.default_rng(seed+501).permutation(arr),2)
        center,scale = a.mean(),a.std()
        supported = 0
        if scale > 1e-12:
            wave = np.exp(2j*math.pi*np.outer((a-center)/scale,f_grid)).mean(axis=0)
            k = int(np.argmax(np.abs(wave)))
            cycles = (b-center) / scale*f_grid[k] - np.angle(wave[k])/(2*math.pi)
            bins, ix, counts = np.unique(np.rint(cycles),return_inverse=True,return_counts=True)
            phase_mean = np.bincount(ix,weights=np.cos(2*math.pi*cycles))/counts
            supported = int(np.sum((counts>=max(4,0.025*len(b))) & (phase_mean>=0.60)))
        # Independent check for nonperiodic clustering. Learn a depth-two
        # partition on a. At each split, require a persistent empty interval
        # wider than both children's central 80% widths, with nontrivial mass.
        def repeats(x,y,depth):
            if min(len(x),len(y)) < max(5,0.04*len(a)):
                return False
            if not depth:
                return True
            xx = np.sort(x)
            j = int(np.argmax(np.diff(xx)))
            t = (xx[j]+xx[j+1])/2
            left,right = y[y<=t],y[y>t]
            if not len(left) or not len(right):
                return False
            width = max(np.ptp(np.quantile(band,[0.1,0.9])) for band in (left,right))
            return bool(right.min()-left.max()>width and
                        repeats(xx[:j+1],left,depth-1) and repeats(xx[j+1:],right,depth-1))
        clustered = repeats(a,b,2)
        return {
            "replicated_clusters": clustered,
            "graph_identified": False,
            "pattern_candidate": detected,
            "replicated_cells": supported,
            "lattice_comb_peak": round(real_lattice_peak, 4),
            "lattice_comb_null_mean": round(float(np.mean(null_peaks)), 4),
            "lattice_best_step_sigma": round(1.0 / best_f, 4),
            "z_lattice_comb": round(z_lattice, 2),
            "ultrametric_defect_real": round(real_ultra, 4),
            "ultrametric_defect_null_mean": round(float(np.mean(null_ultra)), 4),
            "z_ultrametric_collapse": round(z_ultra, 2),
            "max_z": round(max_z, 2),
            "detected": bool(detected and (supported >= 4 or clustered)),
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
        xa = np.asarray(x, dtype=np.float64).ravel() if x is not None else None
        packed = bits is not None and xa is None
        if packed:
            if any(c not in "01" for c in bits):
                raise ValueError("Expected a bit string")
            # Retain the original digit stream. Use disjoint bytes for the
            # other diagnostics. The byte grid is imposed by the reader.
            xa = np.array([int(bits[k:k+8],2) for k in range(0,len(bits)-7,8)],dtype=float)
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
            bits = "" if np.ptp(xa) == 0 else "".join("1" if v >= med else "0" for v in xa)

        c1 = self.scan_digits(bits)
        c2 = self.scan_ordinal_dynamical(xa, n_shuffles=n_shuffles, seed=seed) if xa is not None and len(xa) >= 32 else None
        c3 = self.scan_dual_spectral(xa, n_shuffles=max(n_shuffles, 48), seed=seed + 1) if xa is not None and len(xa) >= 32 else None
        c4 = self.scan_cf_quantization(xa, seed=seed + 2) if xa is not None and len(xa) >= 16 else None
        c5 = self.scan_graph_origin(xa, n_shuffles=n_shuffles, seed=seed + 3) if xa is not None and len(xa) >= 24 else None

        if xa is not None and len(xa) and np.ptp(xa)==0 and c4 is not None:
            c4["detected"] = False
        if packed:
            for item in (c4,c5):
                if item is not None:
                    item["imposed_byte_grid"] = True
                    item["grid_flag"] = item["detected"]
                    item["detected"] = False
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
        if c5 is not None and c5["detected"]:
            candidates.append(("replicated_clusters" if c5.get("replicated_clusters") else "replicated_lattice", float(c5["max_z"]), 1.0, True))

        dom_freqs = list(c3["dominant_dual_freqs"]) if c3 is not None else []

        if candidates:
            candidates.sort(key=lambda t: t[1], reverse=True)
            win_ch, win_z, win_p, _ = candidates[0]
            return CrossRepresentationReport(
                detected=True,
                winning_channel=win_ch,
                confidence_z=win_z,
                kraft_p_bound=win_p,
                summary=f"Pattern candidate via {win_ch} (z={win_z:.2f}, kraft_p={win_p:.2e}).",
                digit_comb=c1,
                ordinal_dynamical=c2,
                dual_spectral=c3,
                cf_quantization=c4,
                graph_origin=c5,
                dominant_dual_freqs=dom_freqs,
            )

        best_z = max(
            0.0,
            float(c2["max_z"]) if c2 is not None else 0.0,
            float(c3["max_z"]) if c3 is not None else 0.0,
            float(c4["max_z"]) if c4 is not None else 0.0,
            float(c5["max_z"]) if c5 is not None else 0.0,
        )
        return CrossRepresentationReport(
            detected=False,
            winning_channel="none",
            confidence_z=best_z,
            kraft_p_bound=c1.kraft_p_bound,
            summary=f"No channel passed its full gate (largest diagnostic score {best_z:.2f}).",
            digit_comb=c1,
            ordinal_dynamical=c2,
            dual_spectral=c3,
            cf_quantization=c4,
            graph_origin=c5,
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
    `CrossRepresentationDetector` and `cross_representation_primitive`."""
    Xtr = np.atleast_2d(np.asarray(X_train, dtype=np.float64))
    ytr = np.asarray(y_train, dtype=np.float64).ravel()
    Xsc = np.atleast_2d(np.asarray(X_screen, dtype=np.float64))
    ysc = np.asarray(y_screen, dtype=np.float64).ravel()
    y_mean = float(np.mean(ytr))
    d = Xtr.shape[1]

    detector = CrossRepresentationDetector(bank_bits=2048, z_threshold=z_threshold)

    selected_specs: List[Tuple[int, float, float, float]] = []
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
            u = (xj - x_min) / x_span
            yc = ytr - y_mean
            cand_freqs = set()
            for f_idx in rep.dominant_dual_freqs:
                cand_freqs.add(max(0.25, f_idx * len(ytr)))
            for f_grid in (0.5, 1.0, 1.5, 2.0, 3.0, 4.0, 5.0, math.pi, math.sqrt(2.0)):
                cand_freqs.add(float(f_grid))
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
    "MDLGeneratorEntry",
    "build_cross_representation_pillar",
    "build_default_constant_bank",
    "build_mdl_constant_bank",
    "cross_representation_primitive",
    "elias_gamma_bits",
]
