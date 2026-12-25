#!/usr/bin/env python3
"""Unit tests for SearchFloorReservoirC10Net and PureDiscreteC10Model.

Verifies:
  1. Exact zero occupancy and exact zero 1-bp SNV wiggle below search floor tau_ns
     (contrasted against non-zero continuous Boltzmann tail wiggle).
  2. Exact finite TF copy-number reservoir bound: sum_{s,g} p(k, s, g) <= N_k for
     SearchFloorReservoirC10Net and integer count <= max_copies[k] for PureDiscreteC10Model,
     with no self-suppression on a single strong site.
  3. Discrete 3D steric clash exclusion (same-groove clash blocked) vs. opposite-groove
     co-binding allowed (opp_pairs >= 1) using real TFin3D footprints.
  4. Exact reverse-complement equivariance (SearchFloorReservoirC10Net < 1e-5,
     PureDiscreteC10Model == 0.0 on non-palindromic sequences).
  5. Healthy non-zero gradients for tau_ns, raw_N, raw_Z, and scanner parameters.
  6. Exact Native == live localhost GAME HTTP equivalence (< 1e-5) for both models.
"""
from __future__ import annotations

import sys
from pathlib import Path
from tempfile import TemporaryDirectory

import numpy as np
import torch

HERE = Path(__file__).resolve().parent
if str(HERE) not in sys.path:
    sys.path.insert(0, str(HERE))

from evaluator import verify_native_game_equivalence  # noqa: E402
from footprint_layer import (  # noqa: E402
    FootprintC10BoltzmannNet,
    StrandTiedScanner,
    load_compact_atlas,
    seqs_to_onehot,
)
from run_footprint_benchmark import build_dna_3d_cooccupancy_vep_bundle  # noqa: E402
from schema import load_bundle, rc  # noqa: E402
from search_floor_models import PureDiscreteC10Model, SearchFloorReservoirC10Net  # noqa: E402

ATLAS_PATH = Path("/home/antigravity/jutaipal/TFin3D/pfmc2/atlas_v03/atlas_v03_compact.json")


def _make_two_word_pwms() -> tuple[np.ndarray, list[str]]:
    words = ["GGAAAGT", "AACAATG"]  # 7-mers: ETS-like major, SOX-like minor
    bmap = {"A": 0, "C": 1, "G": 2, "T": 3}
    pwms = np.full((2, 4, 7), -2.5, dtype=np.float32)
    for k, w in enumerate(words):
        for j, ch in enumerate(w):
            pwms[k, bmap[ch], j] = 2.5
    return pwms, words


def test_exact_zero_wiggle_below_search_floor() -> None:
    pwms, words = _make_two_word_pwms()
    scanner = StrandTiedScanner(init_pwms=pwms, trainable=False)
    # Build a background sequence with one embedded word[0] at pos 15 and pure C/T background elsewhere.
    base = list("C" * 80)
    base[15:22] = list(words[0])
    ref = "".join(base)

    # Create 15 1-bp SNVs far from the motif (positions 40..54, C -> T or A) that remain well below tau_ns.
    alts = []
    for pos in range(40, 55):
        c = list(ref)
        c[pos] = "T" if pos % 2 == 0 else "A"
        alts.append("".join(c))

    x_ref = seqs_to_onehot([ref])
    x_alts = seqs_to_onehot(alts)

    # Confirm all mutated positions stay well below tau_ns = 0.0.
    with torch.no_grad():
        a_ref = scanner(x_ref)
        a_alts = scanner(x_alts)
        assert float(a_ref[0, :, 35:60].max()) < -2.0
        assert float(a_alts[:, :, 35:60].max()) < -2.0

    # 1) Continuous Boltzmann model DOES wiggle (> 0) on sub-floor neutral SNVs.
    cont = FootprintC10BoltzmannNet(scanner, footprints=None, n_steps=2, seed=1)
    with torch.no_grad():
        cont.readout_w.fill_(1.0)
        y_c_ref = float(cont(x_ref).item())
        y_c_alts = cont(x_alts).numpy()
        cont_wiggle = float(np.max(np.abs(y_c_alts - y_c_ref)))
    assert cont_wiggle > 1e-6, f"Expected non-zero continuous wiggle, got {cont_wiggle}"

    # 2) SearchFloorReservoirC10Net (smooth) has EXACT 0.0 occupancy at sub-floor positions and EXACT 0.0 wiggle!
    sfr = SearchFloorReservoirC10Net(scanner, footprints=None, n_steps=2, init_tau_ns=0.0, init_copy_number=2.0, seed=1)
    with torch.no_grad():
        sfr.readout_w.fill_(1.0)
        y_s_ref, p_ref = sfr.forward_with_occupancy(x_ref)
        y_s_alts, p_alts = sfr.forward_with_occupancy(x_alts)
        subfloor_occ = float(p_ref[0, :, 35:60].max().item())
        sfr_wiggle = float(torch.max(torch.abs(y_s_alts - y_s_ref)).item())
    assert subfloor_occ == 0.0, f"Expected exact 0.0 sub-floor occupancy, got {subfloor_occ}"
    assert sfr_wiggle == 0.0, f"Expected exact 0.0 SNV wiggle below tau_ns, got {sfr_wiggle}"

    # 3) STE binary variant also has exact 0.0 wiggle below tau_ns.
    ste = SearchFloorReservoirC10Net(scanner, footprints=None, n_steps=2, ste_binary=True, init_tau_ns=0.0, init_copy_number=2.0, seed=1)
    with torch.no_grad():
        ste.readout_w.fill_(1.0)
        y_ste_ref = ste(x_ref)
        y_ste_alts = ste(x_alts)
        ste_wiggle = float(torch.max(torch.abs(y_ste_alts - y_ste_ref)).item())
    assert ste_wiggle == 0.0, f"Expected exact 0.0 STE wiggle below tau_ns, got {ste_wiggle}"

    # 4) PureDiscreteC10Model also has exact 0.0 wiggle below tau_ns.
    disc = PureDiscreteC10Model.from_reservoir_net(sfr)
    disc.coef = np.array([1.0, 1.0, 0.5], dtype=np.float64)
    disc.intercept = 0.0
    y_d_ref = disc.predict(x_ref)[0]
    y_d_alts = disc.predict(x_alts)
    disc_wiggle = float(np.max(np.abs(y_d_alts - y_d_ref)))
    assert disc_wiggle == 0.0, f"Expected exact 0.0 discrete wiggle below tau_ns, got {disc_wiggle}"

    print(f"PASS zero-wiggle: continuous={cont_wiggle:.6f}, search_floor={sfr_wiggle:.1f}, ste={ste_wiggle:.1f}, discrete={disc_wiggle:.1f}")


def test_finite_reservoir_cap() -> None:
    pwms, words = _make_two_word_pwms()
    scanner = StrandTiedScanner(init_pwms=pwms, trainable=False)

    # Sequence with 1 copy vs. 8 well-separated copies of word[0].
    s1 = list("C" * 80)
    s1[10:17] = list(words[0])
    s8 = list("C" * 80)
    for pos in range(2, 74, 9):
        s8[pos : pos + 7] = list(words[0])
    x = seqs_to_onehot(["".join(s1), "".join(s8)])

    for cap in (1.5, 2.0, 3.0):
        sfr = SearchFloorReservoirC10Net(scanner, footprints=None, n_steps=1, init_tau_ns=0.0, init_copy_number=cap, seed=2)
        with torch.no_grad():
            n_val = float(sfr.copy_numbers()[0].item())
            assert abs(n_val - cap) < 1e-4, f"Expected N_0={cap}, got {n_val}"
            _, p = sfr.forward_with_occupancy(x)
            tot_1 = float((p[0, 0, :].sum() + p[0, 2, :].sum()).item())
            tot_8 = float((p[1, 0, :].sum() + p[1, 2, :].sum()).item())
            assert tot_1 > 0.70, f"Single strong site should not be self-suppressed, got {tot_1}"
            assert tot_8 <= n_val + 1e-5, f"Reservoir cap violated: {tot_8} > {n_val}"
            assert tot_8 > tot_1, f"8 copies ({tot_8}) should exceed 1 copy ({tot_1}) when cap={cap} > 1"

    # Pure discrete integer budget check.
    sfr2 = SearchFloorReservoirC10Net(scanner, footprints=None, n_steps=1, init_tau_ns=0.0, init_copy_number=2.0, seed=2)
    disc = PureDiscreteC10Model.from_reservoir_net(sfr2)
    feats = disc.extract_discrete_features(x)
    assert feats[0, 0] == 1.0, f"Expected 1 discrete copy on s1, got {feats[0, 0]}"
    assert feats[1, 0] == 2.0, f"Expected exact 2 discrete copies on s8 with budget 2, got {feats[1, 0]}"
    print(f"PASS finite reservoir cap: single_occ={tot_1:.3f}, 8_sites_occ(cap=3)={tot_8:.3f} <= 3.0, discrete_8_sites(budget=2)={int(feats[1,0])}")


def test_discrete_3d_clash_vs_opposite_groove() -> None:
    entries, pwms = load_compact_atlas(ATLAS_PATH)
    by_tf = {}
    for i, e in enumerate(entries):
        if e["tf"] in ("SPI1", "SOX4") and e["tf"] not in by_tf:
            by_tf[e["tf"]] = (e, pwms[i])
    sel_e = [by_tf["SPI1"][0], by_tf["SOX4"][0]]
    sel_p = np.stack([by_tf["SPI1"][1], by_tf["SOX4"][1]], axis=0)
    fps = [e["footprint"] for e in sel_e]

    scanner = StrandTiedScanner(init_pwms=sel_p, trainable=False)
    sfr = SearchFloorReservoirC10Net(scanner, footprints=fps, n_steps=2, init_tau_ns=0.0, init_copy_number=3.0, seed=3)
    disc = PureDiscreteC10Model.from_reservoir_net(sfr, clash_thr=0.45, opp_thr=0.50)

    # Check direct pairwise overlap matrix between SPI1 (major, u=0) and SPI1 (u=0) vs SOX4 (minor, u=1).
    cl_same, op_same = disc._pair_overlap(0, 40, 0, 41)
    cl_opp, op_opp = disc._pair_overlap(0, 40, 1, 40)
    assert cl_same > 0.5, f"Expected strong same-groove clash for SPI1-SPI1 at d=1, got {cl_same}"
    assert cl_opp < disc.clash_thr < cl_same, (
        f"Expected opposite-groove SPI1-SOX4 ({cl_opp}) < clash_thr ({disc.clash_thr}) < SPI1-SPI1 ({cl_same})"
    )
    assert op_opp > op_same * 2.0, f"Expected much stronger opposite-groove overlap for SPI1-SOX4 ({op_opp}) than SPI1-SPI1 ({op_same})"
    assert op_opp >= disc.opp_thr, f"SPI1-SOX4 opp ({op_opp}) should exceed opp_thr ({disc.opp_thr})"
    print(f"PASS 3D clash vs opp-groove: SPI1-SPI1 clash={cl_same:.3f} opp={op_same:.3f} | SPI1-SOX4 clash={cl_opp:.3f} opp={op_opp:.3f}")


def test_rc_equivariance_and_gradients() -> None:
    rng = np.random.default_rng(42)
    pwms, _ = _make_two_word_pwms()
    # Add small continuous perturbation so scores are generic floats (like real PFMs / trained filters).
    pwms = pwms + rng.normal(0.0, 0.15, size=pwms.shape).astype(np.float32)
    scanner = StrandTiedScanner(init_pwms=pwms, trainable=True)
    sfr = SearchFloorReservoirC10Net(scanner, footprints=None, n_steps=2, init_tau_ns=-1.0, init_copy_number=2.5, seed=4)
    with torch.no_grad():
        sfr.readout_w.copy_(torch.tensor([[1.3], [-0.8]]))
        sfr.w_syn_opp.fill_(0.4)
        sfr.w_opp_groove.fill_(0.3)

    seqs = ["".join("ACGT"[int(i)] for i in rng.integers(4, size=80)) for _ in range(8)]
    # Plant a non-palindromic hit in each sequence so activations exceed tau_ns.
    seqs = [s[:20] + "GGAAAGT" + s[27:50] + "AACAATG" + s[57:] for s in seqs]
    rc_seqs = [rc(s) for s in seqs]

    x = seqs_to_onehot(seqs)
    x_rc = seqs_to_onehot(rc_seqs)

    with torch.no_grad():
        y, p = sfr.forward_with_occupancy(x)
        y_rc, p_rc = sfr.forward_with_occupancy(x_rc)
        y_diff = float(torch.max(torch.abs(y - y_rc)).item())
        K = sfr.K
        p_exp = torch.cat([p[:, K:, :].flip(2), p[:, :K, :].flip(2)], dim=1)
        p_diff = float(torch.max(torch.abs(p_rc - p_exp)).item())
    assert y_diff < 1e-5, f"SearchFloorReservoirC10Net RC y diff {y_diff}"
    assert p_diff < 1e-5, f"SearchFloorReservoirC10Net RC p diff {p_diff}"

    # PureDiscreteC10Model RC invariance.
    disc = PureDiscreteC10Model.from_reservoir_net(sfr)
    disc.coef = np.array([1.3, -0.8, 0.4], dtype=np.float64)
    disc.intercept = 0.1
    yd = disc.predict(x)
    yd_rc = disc.predict(x_rc)
    d_diff = float(np.max(np.abs(yd - yd_rc)))
    assert d_diff < 1e-12, f"PureDiscreteC10Model RC diff {d_diff}"

    # Gradient health check (tau_ns, raw_N, raw_Z, scanner.weight must all receive finite non-zero gradients!).
    sfr.zero_grad()
    loss = (sfr(x) - torch.linspace(0.0, 2.0, len(seqs))).pow(2).mean()
    loss.backward()
    for name, param in [
        ("tau_ns", sfr.tau_ns),
        ("raw_N", sfr.raw_N),
        ("raw_Z", sfr.raw_Z),
        ("scanner.weight", sfr.scanner.weight),
    ]:
        assert param.grad is not None and torch.isfinite(param.grad).all(), f"Non-finite grad for {name}"
        assert float(param.grad.abs().sum().item()) > 0.0, f"Zero grad for {name}"
    print(f"PASS RC equivariance (sfr_y={y_diff:.2e}, sfr_p={p_diff:.2e}, disc={d_diff:.2e}) & gradient health")


def test_game_http_equivalence() -> None:
    entries, pwms = load_compact_atlas(ATLAS_PATH)
    with TemporaryDirectory() as td:
        bdir, sel_entries, sel_pwms = build_dna_3d_cooccupancy_vep_bundle(
            entries, pwms, Path(td) / "mini_3d", n_train=40, n_val=20, n_test=24, seed=99
        )
        fps = [e["footprint"] for e in sel_entries]
        scanner = StrandTiedScanner(init_pwms=sel_pwms, trainable=False)
        sfr = SearchFloorReservoirC10Net(scanner, footprints=fps, n_steps=2, init_tau_ns=-0.5, init_copy_number=2.0, seed=5)
        with torch.no_grad():
            sfr.readout_w.fill_(0.8)
            sfr.w_syn_opp.fill_(0.4)

        @torch.no_grad()
        def predict_sfr(seqs: list[str]) -> np.ndarray:
            sfr.eval()
            return sfr(seqs_to_onehot(seqs)).cpu().numpy().astype(np.float64)

        bundle = load_bundle(bdir)
        eq_sfr = verify_native_game_equivalence(bundle, predict_sfr, predictor_name="search_floor", batch_size=64, atol=1e-5)

        disc = PureDiscreteC10Model.from_reservoir_net(sfr)
        disc.coef = np.full(scanner.K + 1, 0.7, dtype=np.float64)
        disc.intercept = 0.0

        def predict_disc(seqs: list[str]) -> np.ndarray:
            return disc.predict(seqs_to_onehot(seqs))

        eq_disc = verify_native_game_equivalence(bundle, predict_disc, predictor_name="discrete_hard", batch_size=64, atol=1e-5)

        sfr_nuc = SearchFloorReservoirC10Net(
            scanner, footprints=fps, n_steps=2, init_tau_ns=-0.5, init_copy_number=2.0,
            use_nucleosome=True, init_alpha_nuc=0.5, seed=5,
        )
        with torch.no_grad():
            sfr_nuc.readout_w.fill_(0.8)
            sfr_nuc.w_syn_opp.fill_(0.4)
            sfr_nuc.w_nuc_basal.fill_(0.2)

        @torch.no_grad()
        def predict_nuc(seqs: list[str]) -> np.ndarray:
            sfr_nuc.eval()
            return sfr_nuc(seqs_to_onehot(seqs)).cpu().numpy().astype(np.float64)

        eq_nuc = verify_native_game_equivalence(bundle, predict_nuc, predictor_name="search_floor_nuc", batch_size=64, atol=1e-5)
        print(
            f"PASS GAME HTTP equivalence: sfr pred_diff={eq_sfr['max_pred_diff']:.2e}, "
            f"disc pred_diff={eq_disc['max_pred_diff']:.2e}, nuc pred_diff={eq_nuc['max_pred_diff']:.2e}"
        )


def test_nucleosome_competition_physics() -> None:
    pwms, words = _make_two_word_pwms()
    scanner = StrandTiedScanner(init_pwms=pwms, trainable=False)

    # 1) Low initial alpha_nuc == 0.02 and exact recovery of naked-DNA model as alpha_nuc -> 0.
    sfr_naked = SearchFloorReservoirC10Net(scanner, footprints=None, n_steps=2, init_tau_ns=0.0, init_copy_number=2.5, use_nucleosome=False, seed=7)
    sfr_nuc = SearchFloorReservoirC10Net(scanner, footprints=None, n_steps=2, init_tau_ns=0.0, init_copy_number=2.5, use_nucleosome=True, init_alpha_nuc=0.02, seed=7)
    assert abs(float(sfr_nuc.nucleosome.alpha_nuc().item()) - 0.02) < 1e-4

    # Copy shared parameters and push alpha_nuc -> ~0 to confirm exact naked-DNA reduction on y and p_TF.
    with torch.no_grad():
        sfr_naked.readout_w.copy_(torch.tensor([[1.1], [0.9]]))
        sfr_nuc.readout_w.copy_(sfr_naked.readout_w)
        sfr_nuc.w_nuc_basal.fill_(0.5)
        sfr_nuc.nucleosome.raw_alpha_nuc.fill_(-20.0)
        seq_gc = list("GCGC" * 20)
        seq_gc[20:27] = list(words[0])
        x_test = seqs_to_onehot(["".join(seq_gc)])
        y0, p0 = sfr_naked.forward_with_occupancy(x_test)
        y1, p1, _ = sfr_nuc.forward_full(x_test)
        assert float(torch.max(torch.abs(y1 - y0)).item()) < 1e-6
        assert float(torch.max(torch.abs(p1 - p0)).item()) < 1e-6

    # 2) Sequence specificity: GC-rich > poly(dA:dT) tract, and 10.5-bp WW phasing beats anti-phase.
    with torch.no_grad():
        sfr_nuc.nucleosome.mu_nuc.fill_(0.5)
        sfr_nuc.nucleosome.raw_alpha_nuc.fill_(float(sfr_nuc.nucleosome.alpha_shift.item()) + 1.0)
        gc_seq = "GCGC" * 20
        polya_seq = "AAAA" * 20
        x_spec = seqs_to_onehot([gc_seq, polya_seq])
        _, _, pn_spec = sfr_nuc.forward_full(x_spec)
        mean_gc = float(pn_spec[0, 20:60].mean().item())
        mean_pa = float(pn_spec[1, 20:60].mean().item())
        assert mean_gc > mean_pa + 0.3, f"Expected GC p_nuc ({mean_gc}) >> polyA ({mean_pa})"

        # Exact 10.5-bp phased WW vs 5.25-bp shifted WW at center dyad=40 (matched AT/GC composition).
        phased = list("GC" * 40)
        antiphased = list("GC" * 40)
        for k in (-3, -2, -1, 0, 1, 2, 3):
            p_in = 40 + int(round(k * 10.5))
            if 1 <= p_in < 79:
                phased[p_in] = "A"
                phased[p_in + 1] = "T"
            p_out = 40 + int(round((k + 0.5) * 10.5))
            if 1 <= p_out < 79:
                antiphased[p_out] = "A"
                antiphased[p_out + 1] = "T"
        a_ph = float(sfr_nuc.nucleosome.sequence_affinity(seqs_to_onehot(["".join(phased)]))[0, 0, 40].item())
        a_ap = float(sfr_nuc.nucleosome.sequence_affinity(seqs_to_onehot(["".join(antiphased)]))[0, 0, 40].item())
        assert a_ph > a_ap, f"Expected 10.5-bp in-phase affinity ({a_ph}) > anti-phase ({a_ap})"

    # 3) Mirny collaborative competition: adding a non-overlapping partner TF 22 bp away
    #    inside the same 49-bp nucleosome window strictly INCREASES TF 1's occupancy!
    with torch.no_grad():
        sfr_nuc.nucleosome.mu_nuc.fill_(2.0)
        sfr_nuc.nucleosome.raw_alpha_nuc.fill_(float(sfr_nuc.nucleosome.alpha_shift.item()) + 2.0)
        sfr_nuc.raw_Z.fill_(4.0)  # moderate single-TF affinity so nucleosome suppresses a lone TF
        sfr_naked.raw_Z.fill_(4.0)
        # Single TF (word[0] at pos 24) vs pair (word[0] at pos 24 + word[1] at pos 46, 22 bp apart > 17 bp 3D kernel!).
        s_one = list("GCGC" * 20)
        s_one[24:31] = list(words[0])
        s_two = list(s_one)
        s_two[46:53] = list(words[1])
        x_pair = seqs_to_onehot(["".join(s_one), "".join(s_two)])

        _, p_nk = sfr_naked.forward_with_occupancy(x_pair)
        tf1_nk_one = float((p_nk[0, 0, 20:35].sum() + p_nk[0, 2, 20:35].sum()).item())
        tf1_nk_two = float((p_nk[1, 0, 20:35].sum() + p_nk[1, 2, 20:35].sum()).item())
        assert abs(tf1_nk_two - tf1_nk_one) < 1e-5, "Naked DNA should have no 22-bp interaction"

        _, p_nu, pn_pair = sfr_nuc.forward_full(x_pair)
        tf1_nu_one = float((p_nu[0, 0, 20:35].sum() + p_nu[0, 2, 20:35].sum()).item())
        tf1_nu_two = float((p_nu[1, 0, 20:35].sum() + p_nu[1, 2, 20:35].sum()).item())
        nuc_one = float(pn_pair[0, 25:55].mean().item())
        nuc_two = float(pn_pair[1, 25:55].mean().item())
        assert tf1_nu_one < tf1_nk_one, f"Nucleosome should suppress lonely TF1 ({tf1_nu_one} vs {tf1_nk_one})"
        assert nuc_two < nuc_one, f"Partner TF should help evict nucleosome ({nuc_two} vs {nuc_one})"
        assert tf1_nu_two > tf1_nu_one + 1e-3, f"Mirny collaborative boost failed: {tf1_nu_two} vs {tf1_nu_one}"

        # Exact zero below search floor + finite reservoir cap still hold with nucleosome!
        assert float(p_nu[0, :, 60:75].max().item()) == 0.0
        assert float((p_nu[1, 0, :].sum() + p_nu[1, 2, :].sum()).item()) <= float(sfr_nuc.copy_numbers()[0].item()) + 1e-5

    # 4) Exact RC equivariance and finite non-zero gradients on nucleosome parameters.
    rng = np.random.default_rng(123)
    seqs = ["".join("ACGT"[int(i)] for i in rng.integers(4, size=80)) for _ in range(6)]
    seqs = [s[:22] + words[0] + s[29:48] + words[1] + s[55:] for s in seqs]
    x_f = seqs_to_onehot(seqs)
    x_r = seqs_to_onehot([rc(s) for s in seqs])
    with torch.no_grad():
        sfr_nuc.w_nuc_basal.fill_(0.3)
        yf, pf, pnf = sfr_nuc.forward_full(x_f)
        yr, pr, pnr = sfr_nuc.forward_full(x_r)
        assert float(torch.max(torch.abs(yf - yr)).item()) < 1e-5
        assert float(torch.max(torch.abs(pnr - pnf.flip(1))).item()) < 1e-5

    sfr_nuc.zero_grad()
    loss = (sfr_nuc(x_f) - torch.linspace(0.0, 2.0, len(seqs))).pow(2).mean()
    loss.backward()
    for pname, param in [
        ("raw_alpha_nuc", sfr_nuc.nucleosome.raw_alpha_nuc),
        ("mu_nuc", sfr_nuc.nucleosome.mu_nuc),
        ("w_gc", sfr_nuc.nucleosome.w_gc),
        ("w_polyA", sfr_nuc.nucleosome.w_polyA),
        ("w_rot", sfr_nuc.nucleosome.w_rot),
        ("raw_nuc_sens", sfr_nuc.nucleosome.raw_nuc_sens),
        ("w_nuc_basal", sfr_nuc.w_nuc_basal),
    ]:
        assert param.grad is not None and torch.isfinite(param.grad).all(), f"Non-finite grad for {pname}"
        assert float(param.grad.abs().sum().item()) > 0.0, f"Zero grad for {pname}"

    print(
        f"PASS nucleosome physics: GC_pnuc={mean_gc:.3f} vs polyA={mean_pa:.3f} | "
        f"rot(in/anti)={a_ph:+.2f}/{a_ap:+.2f} | Mirny TF1(1->2)={tf1_nu_one:.3f}->{tf1_nu_two:.3f} "
        f"(nuc {nuc_one:.3f}->{nuc_two:.3f})"
    )


def test_flanked_147bp_nucleosome() -> None:
    pwms, words = _make_two_word_pwms()
    scanner = StrandTiedScanner(init_pwms=pwms, trainable=False)
    rng = np.random.default_rng(77)
    flank_L = "".join("ACGT"[int(i)] for i in rng.integers(4, size=100))
    flank_R = rc(flank_L)  # exact RC-symmetric flanks

    net = SearchFloorReservoirC10Net(
        scanner, footprints=None, n_steps=2, init_tau_ns=0.0, init_copy_number=2.5,
        use_nucleosome=True, init_alpha_nuc=1.5, nuc_half_window=73,
        left_flank=flank_L, right_flank=flank_R, seed=9,
    )
    with torch.no_grad():
        net.readout_w.copy_(torch.tensor([[1.0], [0.8]]))
        net.w_nuc_basal.fill_(0.4)

    seqs = ["".join("ACGT"[int(i)] for i in rng.integers(4, size=80)) for _ in range(4)]
    seqs = [s[:20] + words[0] + s[27:52] + words[1] + s[59:] for s in seqs]
    x_f = seqs_to_onehot(seqs)
    x_r = seqs_to_onehot([rc(s) for s in seqs])
    with torch.no_grad():
        yf, pf, cov_f = net.forward_full(x_f)
        yr, pr, cov_r = net.forward_full(x_r)
        assert cov_f.shape == (4, 80)
        assert float(torch.max(torch.abs(yf - yr)).item()) < 1e-5
        assert float(torch.max(torch.abs(cov_r - cov_f.flip(1))).item()) < 1e-5

    # Verify a poly-T flank (like DREAM's TGCATTTTTTTCACATC) lowers 5' nucleosome masking vs a GC-rich flank!
    fl_gc = "GCGC" * 25
    fl_pa = "GCGC" * 20 + "T" * 20
    net_gc = SearchFloorReservoirC10Net(
        scanner, footprints=None, n_steps=1, init_tau_ns=0.0, use_nucleosome=True,
        init_alpha_nuc=1.5, nuc_half_window=73, left_flank=fl_gc, right_flank=fl_gc, seed=9,
    )
    net_pa = SearchFloorReservoirC10Net(
        scanner, footprints=None, n_steps=1, init_tau_ns=0.0, use_nucleosome=True,
        init_alpha_nuc=1.5, nuc_half_window=73, left_flank=fl_pa, right_flank=fl_gc, seed=9,
    )
    with torch.no_grad():
        x_empty = seqs_to_onehot(["ACGT" * 20])
        _, _, cov_gc = net_gc.forward_full(x_empty)
        _, _, cov_pa = net_pa.forward_full(x_empty)
        m_gc = float(cov_gc[0, :20].mean().item())
        m_pa = float(cov_pa[0, :20].mean().item())
        assert m_gc > m_pa + 0.10, f"Expected GC flank masking ({m_gc}) > poly-T flank ({m_pa})"
    print(f"PASS flanked 147-bp nucleosome: RC diff={float(torch.max(torch.abs(yf - yr))):.2e} | 5' mask(GC/polyT)={m_gc:.3f}/{m_pa:.3f}")


def test_two_zone_36bp_nucleosome() -> None:
    pwms, words = _make_two_word_pwms()
    scanner = StrandTiedScanner(init_pwms=pwms, trainable=False)
    rng = np.random.default_rng(101)
    flank_L = "".join("ACGT"[int(i)] for i in rng.integers(4, size=80))
    flank_R = rc(flank_L)

    net_flat = SearchFloorReservoirC10Net(
        scanner, footprints=None, n_steps=2, init_tau_ns=0.0, init_copy_number=2.5,
        use_nucleosome=True, init_alpha_nuc=1.0, nuc_half_window=73, nuc_two_zone=False,
        left_flank=flank_L, right_flank=flank_R, seed=11,
    )
    net_tz = SearchFloorReservoirC10Net(
        scanner, footprints=None, n_steps=2, init_tau_ns=0.0, init_copy_number=2.5,
        use_nucleosome=True, init_alpha_nuc=1.0, nuc_half_window=73, nuc_two_zone=True, nuc_core_half_window=36,
        left_flank=flank_L, right_flank=flank_R, seed=11,
    )
    # 1) Exact reduction to flat 147-bp boxcar when w_arm_evict -> 1, w_arm_mask -> 1, w_polyA_arm -> 0.
    with torch.no_grad():
        net_flat.readout_w.copy_(torch.tensor([[1.0], [0.8]]))
        net_flat.w_nuc_basal.fill_(0.4)
        net_tz.readout_w.copy_(net_flat.readout_w)
        net_tz.w_nuc_basal.copy_(net_flat.w_nuc_basal)
        net_tz.nucleosome.raw_w_arm_evict.fill_(20.0)
        net_tz.nucleosome.raw_w_arm_mask.fill_(20.0)
        net_tz.nucleosome.w_polyA_arm.fill_(0.0)
        seqs = ["".join("ACGT"[int(i)] for i in rng.integers(4, size=200)) for _ in range(4)]
        seqs = [s[:40] + words[0] + s[47:120] + words[1] + s[127:] for s in seqs]
        x = seqs_to_onehot(seqs)
        y_fl, _, cov_fl = net_flat.forward_full(x)
        y_tz, _, cov_tz = net_tz.forward_full(x)
        boxcar_diff = float(torch.max(torch.abs(y_fl - y_tz)).item())
        assert boxcar_diff < 1e-5, f"Two-zone boxcar limit mismatch: {boxcar_diff}"

        # 2) Strict RC equivariance and non-zero gradients when two-zone arms are active (w_arm=0.5).
        net_tz.nucleosome.raw_w_arm_evict.fill_(0.0)
        net_tz.nucleosome.raw_w_arm_mask.fill_(0.0)
        net_tz.nucleosome.w_polyA_arm.fill_(0.5)
        xr = seqs_to_onehot([rc(s) for s in seqs])
        yf, _, cf = net_tz.forward_full(x)
        yr, _, cr = net_tz.forward_full(xr)
        rc_diff = float(torch.max(torch.abs(yf - yr)).item())
        assert rc_diff < 1e-5 and float(torch.max(torch.abs(cr - cf.flip(1))).item()) < 1e-5

    net_tz.zero_grad()
    loss = (net_tz(x) - torch.linspace(-1.0, 1.0, len(seqs))).pow(2).mean()
    loss.backward()
    for nm, prm in [
        ("raw_w_arm_evict", net_tz.nucleosome.raw_w_arm_evict),
        ("raw_w_arm_mask", net_tz.nucleosome.raw_w_arm_mask),
        ("w_polyA_arm", net_tz.nucleosome.w_polyA_arm),
    ]:
        assert prm.grad is not None and torch.isfinite(prm.grad).all() and float(prm.grad.abs().sum()) > 0.0, f"Bad grad {nm}"

    print(f"PASS two-zone 36-bp nucleosome: boxcar_limit_diff={boxcar_diff:.2e} | RC_diff={rc_diff:.2e} | grads OK")


if __name__ == "__main__":
    test_exact_zero_wiggle_below_search_floor()
    test_finite_reservoir_cap()
    test_discrete_3d_clash_vs_opposite_groove()
    test_rc_equivariance_and_gradients()
    test_nucleosome_competition_physics()
    test_flanked_147bp_nucleosome()
    test_two_zone_36bp_nucleosome()
    test_game_http_equivalence()
    print("ALL SEARCH-FLOOR, DISCRETE & NUCLEOSOME UNIT TESTS PASSED")
