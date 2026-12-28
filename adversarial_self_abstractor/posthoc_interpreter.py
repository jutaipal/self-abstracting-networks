"""Post-Hoc Fine-Grained Biological & Biophysical Interpretation Layer for Adversarial Self-Abstraction.

Public-safe, strictly POST-HOC module (NEVER called during Wake/Sleep discovery or validation
gating — zero data/prior leakage!).

After a self-abstraction run stops and held-out test metrics are locked, `PostHocInterpreter`
takes the discovered operator library (Order1, Order2/ADM, RunLength, PeriodicSpectral,
AsymmetricOffset, CompetitivePartition, CenterSurround, MultiScalePool, and optional EKI priors)
and interprets every operator and multi-operator circuit against external prior knowledge:

  1. Quantitative Tomtom-style motif alignment (IC-weighted Pearson r across shifts & RC)
     against plug-in motif databases (.jaspar, .pfm directories, or built-in canonical fallbacks)
     with column-permutation empirical p-values & Benjamini-Hochberg FDR q-values.
  2. Quantitative novelty tiers: `CANONICAL_MATCH`, `FAMILY_VARIANT`, or `CANDIDATE_NOVEL`,
     plus exact position-by-position divergence diff vs. the canonical reference motif.
  3. Biophysical & structural annotations: CpG methylation-sensitivity flag, optional 3D
     nucleosome-binding structural class (e.g. TFin3D clash atlas), Order-2 pairwise coupling
     fraction & top dinucleotides, polymer run-length physics (poly(dA:dT) vs monotonous [G/C]^k
     correction), Fourier periodicity mapping (10.5-bp helical / 3.6-aa alpha-helix / NRL),
     and compositional circuit translation (oriented syntax, Shea-Ackers steric competition,
     NDR center-surround / directional boundary edges).
  4. Prior-revision audit (for MIXED / EKI runs): lists retained priors, Sleep-pruned priors
     paired with the de novo operators that superseded them, and novel mechanisms outside priors.
"""
from __future__ import annotations

from dataclasses import dataclass
import math
from pathlib import Path
import re
from typing import Any, Optional, Sequence

import numpy as np

BASES = "ACGT"
IUPAC_PROBS: dict[str, tuple[float, float, float, float]] = {
    "A": (0.91, 0.03, 0.03, 0.03),
    "C": (0.03, 0.91, 0.03, 0.03),
    "G": (0.03, 0.03, 0.91, 0.03),
    "T": (0.03, 0.03, 0.03, 0.91),
    "R": (0.47, 0.03, 0.47, 0.03),
    "Y": (0.03, 0.47, 0.03, 0.47),
    "S": (0.03, 0.47, 0.47, 0.03),
    "W": (0.47, 0.03, 0.03, 0.47),
    "K": (0.03, 0.03, 0.47, 0.47),
    "M": (0.47, 0.47, 0.03, 0.03),
    "B": (0.04, 0.32, 0.32, 0.32),
    "D": (0.32, 0.04, 0.32, 0.32),
    "H": (0.32, 0.32, 0.04, 0.32),
    "V": (0.32, 0.32, 0.32, 0.04),
    "N": (0.25, 0.25, 0.25, 0.25),
}

# Built-in zero-network fallback of canonical vertebrate regulatory motifs (used when no external DB is loaded)
BUILTIN_CANONICAL_MOTIFS: list[tuple[str, str, str, str]] = [
    ("SP1/SP2/KLF", "C2H2_ZnF_GCbox", "GGGGCGGGG", "GC-box promoter activator (ubiquitous housekeeping/CpG)"),
    ("NFYA/NFYB", "HistoneFold_CCAAT", "RRCCAATSR", "CCAAT-box histone-fold pioneer (positioned -60..-100 bp upstream of TSS)"),
    ("ETS/ELF/ELK", "ETS_family", "ACCGGAAGT", "ETS promoter/enhancer activator (methyl-sensitive core CGGA)"),
    ("CREB/ATF", "bZIP_CRE", "TGACGTCA", "cAMP-response element palindromic activator (methyl-minus CpG)"),
    ("NRF1", "NRF1", "GCGCATGCGC", "Nuclear respiratory factor 1 (CpG-island housekeeping activator)"),
    ("YY1", "C2H2_ZnF_YY1", "CAAGATGGC", "Initiator/downstream promoter positioning & E-P looping factor"),
    ("CTCF", "C2H2_ZnF_Insulator", "CCACCAGGGGGCGC", "3D architectural insulator & cohesin loop-extrusion barrier"),
    ("EGR1/KLF", "C2H2_ZnF_EGR", "GCGGGGGCG", "Immediate-early GC-rich zinc-finger activator"),
    ("TBP/TATA", "TATA_box", "TATAAAAG", "Canonical TATA core-promoter element (-30 bp upstream of TSS)"),
    ("ZBTB33/KAISO", "BTB_ZnF", "TCTCGCGAGA", "Methyl-CpG / CGCG promoter binder"),
    ("ZNF143/THAP11", "ZnF_SBS", "CCCAGAATGC", "Promoter-proximal architectural activator"),
    ("GABPA", "ETS_GABPA", "CCGGAAGT", "Housekeeping bidirectional promoter ETS factor"),
    ("E2F1/E2F4", "E2F_family", "TTTGGCGC", "Cell-cycle CpG-rich promoter regulator"),
    ("MYC/MAX/USF", "bHLH_Ebox", "CACGTG", "Canonical E-box CpG bHLH activator"),
    ("MEF2A/C", "MADS_AT", "CTAAAAATAG", "AT-rich MADS-box lineage regulator"),
    ("AP1/FOS/JUN", "bZIP_TRE", "TGAGTCA", "Enhancer TPA-response pioneer activator"),
    ("FOXA/FOX", "Forkhead", "GTAAACA", "Winged-helix pioneer nucleosome binder"),
    ("REST/NRSF", "C2H2_Repressor", "TTCAGCACCATGGACAG", "Canonical chromatin repressor (recruits CoREST/HDAC)"),
]


@dataclass
class ReferenceMotif:
    motif_id: str
    tf_name: str
    family: str
    pfm: np.ndarray            # [4, L], columns sum to 1
    log_odds: np.ndarray       # [4, L], zero-mean per column
    ic_per_pos: np.ndarray     # [L], information content in bits (0..2)
    consensus: str
    source: str
    note: str = ""


def pfm_to_log_odds(pfm: np.ndarray, pseudocount: float = 0.01) -> tuple[np.ndarray, np.ndarray]:
    """Convert [4, L] PFM -> (zero-mean log-odds [4, L], IC per position [L] in bits)."""
    p = np.asarray(pfm, dtype=np.float64)
    if p.shape[0] != 4 and p.shape[1] == 4:
        p = p.T
    p = np.maximum(p, 0.0)
    p = (p + pseudocount) / (p.sum(axis=0, keepdims=True) + 4.0 * pseudocount)
    lo = np.log2(p / 0.25)
    lo = lo - lo.mean(axis=0, keepdims=True)
    ic = np.maximum(0.0, 2.0 + np.sum(p * np.log2(np.maximum(p, 1e-12)), axis=0))
    return lo.astype(np.float32), ic.astype(np.float32)


def pfm_to_consensus(pfm: np.ndarray, ic_thresh: float = 0.35) -> str:
    """Convert [4, L] probability matrix to readable IUPAC consensus string."""
    iupac2 = {
        frozenset("AG"): "R", frozenset("CT"): "Y", frozenset("CG"): "S",
        frozenset("AT"): "W", frozenset("GT"): "K", frozenset("AC"): "M",
    }
    p = np.asarray(pfm, dtype=np.float64)
    p = (p + 1e-4) / (p.sum(axis=0, keepdims=True) + 4e-4)
    ic = np.maximum(0.0, 2.0 + np.sum(p * np.log2(np.maximum(p, 1e-12)), axis=0))
    chars = []
    for j in range(p.shape[1]):
        if ic[j] < ic_thresh:
            chars.append("n")
            continue
        order = np.argsort(p[:, j])[::-1]
        if p[order[0], j] >= 0.62:
            chars.append(BASES[order[0]])
        elif p[order[0], j] + p[order[1], j] >= 0.78:
            chars.append(iupac2.get(frozenset((BASES[order[0]], BASES[order[1]])), BASES[order[0]]))
        else:
            chars.append(BASES[order[0]].lower())
    return "".join(chars)


def iupac_to_pfm(consensus: str) -> np.ndarray:
    """Convert IUPAC consensus string (upper or lower case) into a [4, L] PFM."""
    cols = []
    for ch in consensus.strip():
        up = ch.upper()
        if ch.islower() and up in "ACGT":
            # Lowercase indicates weaker/ambiguous base preference
            base_p = np.full(4, 0.15, dtype=np.float32)
            base_p[BASES.index(up)] = 0.55
            cols.append(base_p)
        else:
            cols.append(np.array(IUPAC_PROBS.get(up, (0.25, 0.25, 0.25, 0.25)), dtype=np.float32))
    return np.stack(cols, axis=1) if cols else np.full((4, 1), 0.25, dtype=np.float32)


def w1_to_pfm(w1: np.ndarray, beta_disp: float = 2.0) -> np.ndarray:
    """Convert a discovered zero-mean energy matrix W1 [4, w] -> Boltzmann PFM [4, w]."""
    w = np.asarray(w1, dtype=np.float64)
    w = w - w.mean(axis=0, keepdims=True)
    # Normalize scale gently so softmax produces interpretable IC without collapsing or saturating
    std = float(np.std(w))
    scale = beta_disp / max(std, 0.25) if std > 1e-6 else 1.0
    z = np.clip(w * scale, -12.0, 12.0)
    ez = np.exp(z - z.max(axis=0, keepdims=True))
    return (ez / ez.sum(axis=0, keepdims=True)).astype(np.float32)


def rc_pfm(pfm: np.ndarray) -> np.ndarray:
    return pfm[::-1, ::-1].copy()


def rc_consensus(s: str) -> str:
    comp = str.maketrans("ACGTRYKMSWBDHVNacgtrykmswbdhvn", "TGCAYRMKSWVHDBNtgcayrmkswvhdbn")
    return s.translate(comp)[::-1]


# =============================================================================
# 1. Pluggable External Motif & Structural Knowledge Loaders
# =============================================================================
def load_builtin_canonical_motifs() -> list[ReferenceMotif]:
    refs = []
    for tf, fam, cons, note in BUILTIN_CANONICAL_MOTIFS:
        pfm = iupac_to_pfm(cons)
        lo, ic = pfm_to_log_odds(pfm)
        refs.append(ReferenceMotif(f"BUILTIN:{tf}", tf, fam, pfm, lo, ic, cons, "builtin_canonical", note))
    return refs


def load_jaspar_pfms(jaspar_path: str | Path) -> list[ReferenceMotif]:
    """Parse standard JASPAR `.jaspar`/`.txt` PFM database into ReferenceMotif list."""
    p = Path(jaspar_path)
    if not p.exists():
        return []
    refs: list[ReferenceMotif] = []
    cur_id, cur_name, rows = None, None, []

    def _flush():
        nonlocal cur_id, cur_name, rows
        if cur_id is not None and len(rows) == 4:
            mat = np.asarray(rows, dtype=np.float64)
            col_s = np.maximum(mat.sum(axis=0, keepdims=True), 1e-9)
            pfm = (mat / col_s).astype(np.float32)
            lo, ic = pfm_to_log_odds(pfm)
            refs.append(ReferenceMotif(
                motif_id=cur_id, tf_name=cur_name, family="JASPAR_CORE",
                pfm=pfm, log_odds=lo, ic_per_pos=ic, consensus=pfm_to_consensus(pfm), source="JASPAR2024",
            ))
        cur_id, cur_name, rows = None, None, []

    for line in p.read_text().splitlines():
        s = line.strip()
        if not s:
            continue
        if s.startswith(">"):
            _flush()
            parts = s[1:].split()
            cur_id = parts[0]
            cur_name = parts[1] if len(parts) > 1 else parts[0]
        elif "[" in s and "]" in s:
            inner = s[s.index("[") + 1 : s.index("]")].strip()
            vals = [float(x) for x in inner.split()]
            rows.append(vals)
    _flush()
    return refs


def load_pfm_directory(pfm_dir: str | Path, source_label: str = "HT-SELEX") -> list[ReferenceMotif]:
    """Load 4-row tab/whitespace-delimited `.pfm` files from a directory."""
    d = Path(pfm_dir)
    if not d.exists():
        return []
    refs: list[ReferenceMotif] = []
    for fp in sorted(d.glob("*.pfm")):
        try:
            rows = []
            for ln in fp.read_text().splitlines():
                parts = ln.strip().split()
                if not parts:
                    continue
                if parts[0] in ("A", "C", "G", "T"):
                    parts = parts[1:]
                vals = [float(x) for x in parts]
                if vals:
                    rows.append(vals)
            if len(rows) == 4:
                mat = np.asarray(rows, dtype=np.float64)
                pfm = (mat / np.maximum(mat.sum(axis=0, keepdims=True), 1e-9)).astype(np.float32)
                lo, ic = pfm_to_log_odds(pfm)
                tf = fp.stem.split("_")[0]
                refs.append(ReferenceMotif(
                    motif_id=fp.stem, tf_name=tf, family=source_label,
                    pfm=pfm, log_odds=lo, ic_per_pos=ic, consensus=pfm_to_consensus(pfm), source=source_label,
                ))
        except Exception:
            continue
    return refs


def load_structural_clash_tsv(tsv_path: str | Path) -> dict[str, dict[str, Any]]:
    """Load 3D nucleosome-binding structural annotations (e.g. TFin3D nucleosome clash atlas)."""
    p = Path(tsv_path)
    if not p.exists():
        return {}
    out: dict[str, dict[str, Any]] = {}
    lines = p.read_text().splitlines()
    if len(lines) < 2:
        return {}
    hdr = lines[0].split("\t")
    for ln in lines[1:]:
        parts = ln.split("\t")
        if len(parts) < len(hdr):
            continue
        row = dict(zip(hdr, parts))
        tf = row.get("tf", "").upper()
        if tf:
            out[tf] = {
                "structural_class": row.get("structural_class", "unknown"),
                "rot_mod_10p5bp": float(row["rot_mod_10p5bp"]) if "rot_mod_10p5bp" in row else None,
                "mean_clash_core": float(row["mean_clash_core"]) if "mean_clash_core" in row else None,
                "peel_relief_outer36": float(row["peel_relief_outer36"]) if "peel_relief_outer36" in row else None,
            }
    return out


# =============================================================================
# 2. Quantitative Tomtom-Style Motif Alignment + Permutation FDR + Diff
# =============================================================================
def _align_lo_pair(
    q_lo: np.ndarray,
    q_ic: np.ndarray,
    r_lo: np.ndarray,
    r_ic: np.ndarray,
    min_ov_floor: int = 5,
) -> tuple[float, int, bool, int]:
    """IC-weighted Pearson correlation across all ungapped alignments & orientations.

    Returns (best_score, best_offset, best_is_rc, best_overlap_len).
    Offset convention: query pos i aligns with ref pos (i - offset).
    """
    L1, L2 = q_lo.shape[1], r_lo.shape[1]
    min_ov = min(min_ov_floor, L1, L2)
    best_r, best_off, best_rc, best_ov = -1.0, 0, False, min_ov

    for is_rc in (False, True):
        rl = r_lo[::-1, ::-1] if is_rc else r_lo
        ri = r_ic[::-1] if is_rc else r_ic
        for off in range(-(L2 - min_ov), L1 - min_ov + 1):
            a0, a1 = max(0, off), min(L1, off + L2)
            b0, b1 = max(0, -off), min(L2, L1 - off)
            ov = a1 - a0
            if ov < min_ov:
                continue
            # IC weight per aligned column emphasizes informative core bases over noisy flanks
            col_w = np.sqrt(np.maximum(q_ic[a0:a1], 0.15) * np.maximum(ri[b0:b1], 0.15))  # [ov]
            va = (q_lo[:, a0:a1] * col_w[None, :]).ravel()
            vb = (rl[:, b0:b1] * col_w[None, :]).ravel()
            na, nb = float(np.linalg.norm(va)), float(np.linalg.norm(vb))
            if na > 1e-7 and nb > 1e-7:
                raw_cos = float(np.dot(va, vb) / (na * nb))
                # Penalize tiny overlaps gently using overlap fraction of query informative core
                ov_cov = float(q_ic[a0:a1].sum()) / max(float(q_ic.sum()), 1e-6)
                score = raw_cos * math.sqrt(min(1.0, ov_cov + 0.12))
                if score > best_r:
                    best_r, best_off, best_rc, best_ov = score, off, is_rc, ov
    return best_r, best_off, best_rc, best_ov


def _detect_cpg_motif(pfm: np.ndarray) -> dict[str, Any]:
    """Detect whether a motif contains a high-information CpG dinucleotide (methylation-sensitive!)."""
    L = pfm.shape[1]
    best_cpg = 0.0
    best_pos = -1
    for j in range(L - 1):
        p_cg = float(pfm[1, j] * pfm[2, j + 1])  # C at j, G at j+1
        if p_cg > best_cpg:
            best_cpg, best_pos = p_cg, j
    return {
        "has_cpg_core": bool(best_cpg >= 0.30),
        "max_cpg_prob": round(best_cpg, 3),
        "cpg_pos": int(best_pos) if best_cpg >= 0.30 else None,
    }


def _alignment_diff_strings(q_pfm: np.ndarray, ref: ReferenceMotif, off: int, is_rc: bool) -> dict[str, Any]:
    """Produce human-readable aligned consensus strings + exact divergent column indices."""
    r_pfm = rc_pfm(ref.pfm) if is_rc else ref.pfm
    q_s = pfm_to_consensus(q_pfm)
    r_s = pfm_to_consensus(r_pfm)
    L1, L2 = len(q_s), len(r_s)
    start = min(0, off)
    end = max(L1, off + L2)
    q_line, m_line, r_line = [], [], []
    divergent_pos = []
    for x in range(start, end):
        qi = x
        ri = x - off
        qc = q_s[qi] if 0 <= qi < L1 else "-"
        rc_c = r_s[ri] if 0 <= ri < L2 else "-"
        q_line.append(qc)
        r_line.append(rc_c)
        if 0 <= qi < L1 and 0 <= ri < L2:
            col_cos = float(np.dot(q_pfm[:, qi] - 0.25, r_pfm[:, ri] - 0.25) / (
                (np.linalg.norm(q_pfm[:, qi] - 0.25) + 1e-8) * (np.linalg.norm(r_pfm[:, ri] - 0.25) + 1e-8)
            ))
            if col_cos >= 0.70:
                m_line.append("|")
            elif col_cos >= 0.25:
                m_line.append(":")
            else:
                m_line.append(".")
                divergent_pos.append(int(qi))
        else:
            m_line.append(" ")
    return {
        "query_aligned": "".join(q_line),
        "match_bars": "".join(m_line),
        "ref_aligned": "".join(r_line),
        "divergent_query_positions": divergent_pos,
    }


# =============================================================================
# 3. Main PostHocInterpreter Class
# =============================================================================
class PostHocInterpreter:
    """Strictly post-hoc fine-grained biological & biophysical interpreter for ASA libraries."""

    def __init__(
        self,
        jaspar_path: Optional[str | Path] = None,
        pfm_dirs: Sequence[tuple[str | Path, str]] = (),
        structural_tsv: Optional[str | Path] = None,
        include_builtin_fallback: bool = True,
        bin_bp: int = 50,
        n_perm: int = 200,
        seed: int = 0,
    ):
        self.bin_bp = int(bin_bp)
        self.n_perm = int(n_perm)
        self.rng = np.random.default_rng(seed)
        self.references: list[ReferenceMotif] = []
        if jaspar_path is not None:
            self.references.extend(load_jaspar_pfms(jaspar_path))
        for pdir, lbl in pfm_dirs:
            self.references.extend(load_pfm_directory(pdir, source_label=lbl))
        if include_builtin_fallback or not self.references:
            self.references.extend(load_builtin_canonical_motifs())
        self.structural_map = load_structural_clash_tsv(structural_tsv) if structural_tsv is not None else {}

    def _lookup_structural(self, tf_name: str) -> Optional[dict[str, Any]]:
        if not self.structural_map:
            return None
        key = re.sub(r"\(.*\)", "", tf_name).split("::")[0].upper()
        if key in self.structural_map:
            return self.structural_map[key]
        # Family prefix lookup (e.g., SP1 -> SP2, ELF3 -> ELF1)
        pref = re.sub(r"[0-9]+$", "", key)
        if len(pref) >= 2:
            for k, v in self.structural_map.items():
                if k.startswith(pref):
                    return {**v, "matched_paralog": k}
        return None

    def match_motif(self, q_pfm: np.ndarray, top_k: int = 3) -> dict[str, Any]:
        """Match a discovered [4, w] PFM against all loaded reference motifs with empirical p-value."""
        q_lo, q_ic = pfm_to_log_odds(q_pfm)
        scored = []
        for ref in self.references:
            if ref.pfm.shape[1] < 4:
                continue
            r, off, is_rc, ov = _align_lo_pair(q_lo, q_ic, ref.log_odds, ref.ic_per_pos)
            scored.append((r, off, is_rc, ov, ref))
        scored.sort(key=lambda t: -t[0])

        # Deduplicate by TF name (keep strongest variant per TF)
        top_matches = []
        seen_tfs = set()
        for r, off, is_rc, ov, ref in scored:
            tf_key = ref.tf_name.upper()
            if tf_key in seen_tfs:
                continue
            seen_tfs.add(tf_key)
            top_matches.append((r, off, is_rc, ov, ref))
            if len(top_matches) >= top_k:
                break

        best_r, best_off, best_rc, best_ov, best_ref = top_matches[0]

        # Empirical null via column-shuffled permutations of query PFM against a random sample of 40 refs
        null_scores = []
        n_refs = len(self.references)
        if n_refs > 0 and self.n_perm > 0:
            sample_refs = [self.references[int(i)] for i in self.rng.integers(0, n_refs, size=min(30, n_refs))]
            for _ in range(self.n_perm):
                perm_cols = self.rng.permutation(q_lo.shape[1])
                shuf_lo = q_lo[:, perm_cols]
                shuf_ic = q_ic[perm_cols]
                # Also randomly permute alphabet rows so background base composition doesn't bias null
                perm_rows = self.rng.permutation(4)
                shuf_lo = shuf_lo[perm_rows, :]
                ref_i = sample_refs[int(self.rng.integers(0, len(sample_refs)))]
                sr, _, _, _ = _align_lo_pair(shuf_lo, shuf_ic, ref_i.log_odds, ref_i.ic_per_pos)
                null_scores.append(sr)
            emp_p = float((1 + sum(1 for s in null_scores if s >= best_r)) / (1 + len(null_scores)))
        else:
            emp_p = 1.0

        diff = _alignment_diff_strings(q_pfm, best_ref, best_off, best_rc)
        cpg = _detect_cpg_motif(q_pfm)
        struct = self._lookup_structural(best_ref.tf_name)

        return {
            "consensus": pfm_to_consensus(q_pfm),
            "rc_consensus": rc_consensus(pfm_to_consensus(q_pfm)),
            "total_ic_bits": round(float(q_ic.sum()), 2),
            "best_tf": best_ref.tf_name,
            "best_motif_id": best_ref.motif_id,
            "best_source": best_ref.source,
            "best_r": round(float(best_r), 3),
            "empirical_p": round(emp_p, 4),
            "aligned_rc": bool(best_rc),
            "overlap_bp": int(best_ov),
            "alignment_diff": diff,
            "top_matches": [
                {"tf": ref.tf_name, "id": ref.motif_id, "source": ref.source, "r": round(float(r), 3), "consensus": ref.consensus}
                for r, _, _, _, ref in top_matches
            ],
            "cpg_sensitivity": cpg,
            "structural_3d": struct,
        }

    def interpret_library(
        self,
        operators: Sequence[Any],
        head_weights_std: Optional[Sequence[float]] = None,
        pruned_log: Optional[Sequence[str]] = None,
        initial_prior_names: Optional[dict[str, str]] = None,
    ) -> dict[str, Any]:
        """Interpret a complete discovered operator library (live dataclasses OR serialized audit dicts)."""
        n_ops = len(operators)
        w_list = [float(head_weights_std[i]) if (head_weights_std is not None and i < len(head_weights_std)) else 0.0 for i in range(n_ops)]

        # Pass 1: Interpret all atomic / Level-1 operators first so compositions inherit readable biological names!
        interp_items: list[dict[str, Any]] = []
        id_to_bio_name: dict[str, str] = {}
        motif_pvals: list[tuple[int, float]] = []

        for idx, op in enumerate(operators):
            th = w_list[idx]
            # Support both live operator objects and serialized summary dicts
            if isinstance(op, dict):
                op_id = op["op_id"]
                otype = op["type"]
                theta = float(op.get("theta", th))
                w1 = np.asarray(op["w1"], dtype=np.float32) if "w1" in op else None
                w2 = np.asarray(op["w2"], dtype=np.float32) if "w2" in op else None
                pattern = op.get("pattern", "")
                radius = op.get("radius", op.get("pool_radius", 0))
                run_len = op.get("run_len", 5)
                period = op.get("period", None)
                u_vec = np.asarray(op["u"], dtype=np.float32) if "u" in op else None
                note_raw = op.get("note", "")
                origin = op.get("origin", "")
            else:
                op_id = op.op_id
                otype = type(op).__name__
                theta = th
                w1 = getattr(op, "w1", None)
                w2 = getattr(op, "w2", None)
                pattern = getattr(op, "track_name", "")
                radius = getattr(op, "pool_radius_bins", 0)
                run_len = getattr(op, "run_len", 5)
                period = getattr(op, "period", None)
                u_vec = getattr(op, "u", None)
                note_raw = ""
                origin = getattr(op, "origin", "")

            role = "activator / opener" if theta >= 0 else "repressor / closer"
            win_bp = (2 * int(radius) + 1) * self.bin_bp if isinstance(radius, (int, np.integer)) else self.bin_bp

            if otype in ("EKI_Prior", "EKIFixedTrackFactor"):
                clean = pattern.replace("EKI:", "").replace("TF_", "")
                id_to_bio_name[op_id] = clean
                struct = self._lookup_structural(clean)
                interp_items.append({
                    "op_id": op_id, "class": "EKI_Prior", "theta": round(theta, 4), "role": role,
                    "bio_label": clean, "tier": "RETAINED_PRIOR",
                    "structural_3d": struct,
                    "interpretation": f"Retained prior '{clean}' acting as {role} (θ={theta:+.3f}).",
                })
            elif otype in ("Order1Factor", "Order2Factor"):
                if w1 is not None and w1.shape[1] >= 4:
                    q_pfm = w1_to_pfm(w1)
                    m = self.match_motif(q_pfm)
                elif w1 is None and len(pattern) >= 4 and not pattern.startswith("Macro"):
                    q_pfm = iupac_to_pfm(pattern)
                    m = self.match_motif(q_pfm)
                else:
                    m = None

                if m is not None:
                    motif_pvals.append((len(interp_items), m["empirical_p"]))
                    # Coupling fraction for Order-2 ADMs
                    o2_info = None
                    if otype == "Order2Factor" and w2 is not None and w1 is not None:
                        frac = float(np.linalg.norm(w2) / (np.linalg.norm(w1) + np.linalg.norm(w2) + 1e-8))
                        o2_info = {"pairwise_energy_fraction": round(frac, 3), "lag": int(op.lag if not isinstance(op, dict) else op.get("lag", 1))}
                    cpg_tag = " [methyl-sensitive CpG core]" if m["cpg_sensitivity"]["has_cpg_core"] else ""
                    s3d = m["structural_3d"]
                    s3d_tag = f" [3D nucleosome class: {s3d['structural_class']}]" if s3d else ""
                    bio_lbl = f"{m['best_tf']} ({m['consensus']})"
                    id_to_bio_name[op_id] = m["best_tf"]
                    interp_items.append({
                        "op_id": op_id, "class": otype, "theta": round(theta, 4), "role": role,
                        "scale_bp": win_bp, "bio_label": bio_lbl, "origin": origin,
                        "motif_match": m, "order2_coupling": o2_info,
                        "interpretation": (
                            f"De novo {win_bp}-bp {role} matching {m['best_tf']} "
                            f"(r={m['best_r']:.2f}, p={m['empirical_p']:.4f}, {m['consensus']}){cpg_tag}{s3d_tag}."
                        ),
                    })
                else:
                    # Macroscopic w=1..2 composition operator
                    bio_lbl = f"Macro-{otype}({pattern})"
                    id_to_bio_name[op_id] = bio_lbl
                    interp_items.append({
                        "op_id": op_id, "class": otype, "theta": round(theta, 4), "role": role,
                        "scale_bp": win_bp, "bio_label": bio_lbl, "tier": "MACRO_COMPOSITION",
                        "interpretation": f"Macroscopic {win_bp}-bp dinucleotide/base composition law ({pattern}; {note_raw}) acting as {role}.",
                    })
            elif otype in ("RunLength", "RunLengthHomopolymerFactor"):
                pref = pattern
                if u_vec is not None:
                    pref = "[" + "".join(BASES[i] for i in range(4) if u_vec[i] > 0) + f"]^{run_len}"
                if ("A" in pref or "T" in pref) and ("G" not in pref and "C" not in pref):
                    phys = "Poly(dA:dT) intrinsic stiff nucleosome-excluding homopolymer tract (Segal & Widom 2009)"
                elif ("G" in pref or "C" in pref) and theta < 0:
                    phys = "Negative monotonous [G/C]^k homopolymer correction: separates low-complexity GGGGG/CCCCC runs from true TF-rich CpG islands"
                elif ("G" in pref or "C" in pref) and theta >= 0:
                    phys = "Contiguous G/C-rich promoter tract (potential G-quadruplex / nucleosome-destabilizing run)"
                else:
                    phys = f"Contiguous {run_len}-mer simple-repeat / low-complexity tract"
                id_to_bio_name[op_id] = f"Run{pref}"
                interp_items.append({
                    "op_id": op_id, "class": "RunLengthHomopolymerFactor", "theta": round(theta, 4), "role": role,
                    "scale_bp": win_bp, "bio_label": f"Run {pref}", "tier": "BIOPHYSICAL_TRACT",
                    "interpretation": f"{phys} (k={run_len}, {win_bp}-bp window, θ={theta:+.3f}).",
                })
            elif otype in ("PeriodicSpectral", "PeriodicSpectralFactor"):
                T = float(period) if period is not None else 10.5
                if 9.5 <= T <= 11.2:
                    phys = "B-DNA ~10.5-bp helical repeat / nucleosome rotational phasing"
                elif 2.8 <= T <= 3.2:
                    phys = "3-bp coding triplet / codon periodicity"
                elif 3.3 <= T <= 3.9:
                    phys = "3.6-residue alpha-helix amphipathic periodicity"
                elif 160.0 <= T <= 220.0:
                    phys = "Nucleosome repeat length (NRL) array phasing"
                else:
                    phys = f"Phase-invariant periodic oscillation at T={T:.2f}"
                id_to_bio_name[op_id] = f"Periodic(T={T:.1f})"
                interp_items.append({
                    "op_id": op_id, "class": "PeriodicSpectralFactor", "theta": round(theta, 4), "role": role,
                    "period": round(T, 2), "bio_label": f"Periodic T={T:.2f}", "tier": "BIOPHYSICAL_PERIODIC",
                    "interpretation": f"{phys} (θ={theta:+.3f}).",
                })
            else:
                # Defer higher-order compositions to Pass 2 so parent bio names are resolved
                interp_items.append({"_deferred": True, "raw_op": op, "idx": idx, "theta": theta, "op_id": op_id, "otype": otype})

        # Benjamini-Hochberg FDR q-values + novelty tier assignment across all discovered motifs
        if motif_pvals:
            m_n = len(motif_pvals)
            order = sorted(range(m_n), key=lambda k: motif_pvals[k][1])
            qvals = [1.0] * m_n
            prev_q = 1.0
            for rank_rev in range(m_n - 1, -1, -1):
                k = order[rank_rev]
                p_k = motif_pvals[k][1]
                q_k = min(prev_q, p_k * m_n / float(rank_rev + 1))
                qvals[k] = q_k
                prev_q = q_k
            for k, (item_idx, _) in enumerate(motif_pvals):
                it = interp_items[item_idx]
                mm = it["motif_match"]
                q_k = round(float(qvals[k]), 4)
                mm["fdr_q"] = q_k
                if mm["best_r"] >= 0.80 and q_k < 0.05:
                    tier = "CANONICAL_MATCH"
                elif mm["best_r"] >= 0.65 and q_k < 0.10:
                    tier = "FAMILY_VARIANT"
                else:
                    tier = "CANDIDATE_NOVEL"
                it["tier"] = tier

        # Pass 2: Resolve higher-order compositional circuits with human-readable biological parent names!
        circuits = []
        for idx, it in enumerate(interp_items):
            if not it.get("_deferred"):
                continue
            op = it["raw_op"]; theta = it["theta"]; op_id = it["op_id"]; otype = it["otype"]
            role = "cooperative/positive" if theta >= 0 else "antagonistic/contrast"
            parents: list[str] = []
            syntax_kind = "higher_order"
            param_label = ""
            if isinstance(op, dict):
                pat = op.get("pattern", "")
                if otype in ("AsymOffset", "AsymmetricOffsetComposition"):
                    m_p = re.match(r"(.+)->(.+)\s+\(([+-]?\d+)\)", pat)
                    pa, pb, off = (m_p.group(1), m_p.group(2), int(m_p.group(3))) if m_p else ("?", "?", 0)
                    na, nb = id_to_bio_name.get(pa, pa), id_to_bio_name.get(pb, pb)
                    bp_off = off * self.bin_bp
                    dir_s = "downstream" if bp_off > 0 else ("upstream" if bp_off < 0 else "co-localized")
                    desc = f"Oriented syntax: '{na}' paired with '{nb}' {abs(bp_off)} bp {dir_s} (δ={bp_off:+d} bp, θ={theta:+.3f})."
                    parents = [pa, pb]
                    syntax_kind = "asym_offset"
                    param_label = f"δ = {bp_off:+d} bp"
                elif otype in ("CenterSurr", "CenterSurroundFactor"):
                    m_c = re.match(r"(\w+)\(([^,]+),\s*r=(\d+)\)", pat)
                    cmode, pid, rout = (m_c.group(1), m_c.group(2), int(m_c.group(3))) if m_c else ("dog", "?", 2)
                    pn = id_to_bio_name.get(pid, pid)
                    parents = [pid]
                    if cmode == "dog":
                        desc = f"NDR center-vs-flank contrast around '{pn}' (±{rout*self.bin_bp} bp surround, θ={theta:+.3f})."
                        syntax_kind = "center_surround_dog"
                        param_label = f"DoG ±{rout*self.bin_bp} bp"
                    else:
                        desc = f"Directional chromatin boundary edge across '{pn}' (±{rout*self.bin_bp} bp step, θ={theta:+.3f})."
                        syntax_kind = "center_surround_edge"
                        param_label = f"Edge ±{rout*self.bin_bp} bp"
                elif otype in ("StericComp", "CompetitivePartitionFactor"):
                    parts = pat.split(" vs ")
                    pa, pb = (parts[0], parts[1]) if len(parts) == 2 else (pat, "?")
                    na, nb = id_to_bio_name.get(pa, pa), id_to_bio_name.get(pb, pb)
                    desc = f"Shea-Ackers steric competition / saturation between '{na}' and '{nb}' (θ={theta:+.3f})."
                    parents = [pa, pb]
                    syntax_kind = "steric_comp"
                    param_label = "Shea–Ackers"
                elif otype in ("L2MS", "MultiScalePoolFactor"):
                    m_m = re.match(r"([^,]+),\s*r=(\d+)", pat)
                    pid, rad = (m_m.group(1), int(m_m.group(2))) if m_m else (pat, 2)
                    pn = id_to_bio_name.get(pid, pid)
                    desc = f"Level-2 multi-scale domain pooling of '{pn}' (±{rad*self.bin_bp} bp, θ={theta:+.3f})."
                    parents = [pid]
                    syntax_kind = "multiscale_pool"
                    param_label = f"Pool ±{rad*self.bin_bp} bp"
                else:
                    desc = f"Higher-order composition {otype} ({pat}, θ={theta:+.3f})."
            else:
                if hasattr(op, "signed_offset"):
                    na, nb = id_to_bio_name.get(op.parent_a, op.parent_a), id_to_bio_name.get(op.parent_b, op.parent_b)
                    bp_off = op.signed_offset * self.bin_bp
                    dir_s = "downstream" if bp_off > 0 else ("upstream" if bp_off < 0 else "co-localized")
                    desc = f"Oriented syntax: '{na}' paired with '{nb}' {abs(bp_off)} bp {dir_s} (δ={bp_off:+d} bp, θ={theta:+.3f})."
                    parents = [op.parent_a, op.parent_b]
                    syntax_kind = "asym_offset"
                    param_label = f"δ = {bp_off:+d} bp"
                elif hasattr(op, "contrast_mode"):
                    pn = id_to_bio_name.get(op.parent_id, op.parent_id)
                    bp_r = op.radius_out * self.bin_bp
                    parents = [op.parent_id]
                    if op.contrast_mode == "dog":
                        desc = f"NDR center-vs-flank contrast around '{pn}' (±{bp_r} bp surround, θ={theta:+.3f})."
                        syntax_kind = "center_surround_dog"
                        param_label = f"DoG ±{bp_r} bp"
                    else:
                        desc = f"Directional chromatin boundary edge across '{pn}' (±{bp_r} bp step, θ={theta:+.3f})."
                        syntax_kind = "center_surround_edge"
                        param_label = f"Edge ±{bp_r} bp"
                elif hasattr(op, "gamma_a"):
                    na, nb = id_to_bio_name.get(op.parent_a, op.parent_a), id_to_bio_name.get(op.parent_b, op.parent_b)
                    desc = f"Shea-Ackers steric competition: '{na}' vs '{nb}' (γ=({op.gamma_a:.2f},{op.gamma_b:.2f}), θ={theta:+.3f})."
                    parents = [op.parent_a, op.parent_b]
                    syntax_kind = "steric_comp"
                    param_label = f"γ=({op.gamma_a:.1f},{op.gamma_b:.1f})"
                elif hasattr(op, "parent_id"):
                    pn = id_to_bio_name.get(op.parent_id, op.parent_id)
                    bp_r = op.pool_radius_bins * self.bin_bp
                    desc = f"Level-2 multi-scale domain pooling of '{pn}' (±{bp_r} bp, θ={theta:+.3f})."
                    parents = [op.parent_id]
                    syntax_kind = "multiscale_pool"
                    param_label = f"Pool ±{bp_r} bp"
                else:
                    desc = f"Higher-order operator {otype} (θ={theta:+.3f})."

            resolved = {
                "op_id": op_id, "class": otype, "theta": round(theta, 4), "role": role,
                "tier": "HIGHER_ORDER_SYNTAX", "parents": parents,
                "syntax_kind": syntax_kind, "param_label": param_label,
                "interpretation": desc,
            }
            interp_items[idx] = resolved
            circuits.append(desc)

        # Prior-revision audit (for MIXED / EKI runs)
        retained_priors = [it["bio_label"] for it in interp_items if it.get("tier") == "RETAINED_PRIOR"]
        pruned_details = []
        for entry in (pruned_log or []):
            m_pr = re.search(r"SLEEP_PRUNE\(([^,]+),", entry)
            pid = m_pr.group(1) if m_pr else entry
            pname = (initial_prior_names or {}).get(pid, pid)
            pruned_details.append({"pruned_id": pid, "pruned_name": pname, "raw_event": entry})

        tier_counts: dict[str, int] = {}
        for it in interp_items:
            t = it.get("tier", "OTHER")
            tier_counts[t] = tier_counts.get(t, 0) + 1

        return {
            "n_reference_motifs": len(self.references),
            "n_structural_annotations": len(self.structural_map),
            "tier_summary": tier_counts,
            "retained_priors": retained_priors,
            "sleep_pruned_priors": pruned_details,
            "higher_order_circuits": circuits,
            "operators": interp_items,
        }


def format_interpretation_markdown(report: dict[str, Any], title: str = "Post-Hoc Biological Interpretation") -> str:
    """Render a structured `PostHocInterpreter.interpret_library` output into clean Markdown."""
    lines = [
        f"## {title}",
        f"*Reference database: {report['n_reference_motifs']} motifs, {report['n_structural_annotations']} 3D structural annotations. Tier summary: {report['tier_summary']}*",
        "",
        "| Op ID | Class | θ | Novelty / Tier | Fine-Grained Interpretation |",
        "|---|---|---:|---|---|",
    ]
    for it in report["operators"]:
        lines.append(
            f"| `{it['op_id']}` | {it['class']} | `{it['theta']:+.3f}` | **{it.get('tier', '')}** | {it['interpretation']} |"
        )
    if report["sleep_pruned_priors"]:
        lines.append("")
        lines.append("**Sleep-Pruned Priors:** " + "; ".join(f"`{p['pruned_name']}` ({p['raw_event']})" for p in report["sleep_pruned_priors"]))
    return "\n".join(lines)
