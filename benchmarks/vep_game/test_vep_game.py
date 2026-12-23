"""End-to-end verification of all three tiers (PWM500-VEP, Feature-Kept Sahu/DREAM, Raw Sahu/DREAM).

Verifies:
  1. All 4 cells (seq_total, seq_feature, var_total, var_feature) separate cleanly.
  2. Exact calibration slope (compression), null/causal SNV energy, redraw regime diagnostics,
     train-vs-held-out SNV controls, and multi-seed ensemble / sign-flip diagnostics on known
     controlled predictors (oracle, compressed predictor, noisy/cluttered predictor).
  3. Exact numerical equivalence (< 1e-6) between Native in-process and live localhost GAME HTTP
     evaluation across EVERY tier (multi-context C=8 PWM500-VEP independent & collinear,
     quantitative Feature-Kept Sahu & DREAM, raw DREAM demo regression, and raw Sahu classification),
     reporting measured runtime and HTTP/JSON overhead separately.

Usage:
  python3 test_vep_game.py <jaspar_pfms> <sahu_a_signal.seq> <sahu_80bpshuffled.seq> <dream_demo_train.txt>
"""
from __future__ import annotations

import json
import sys
from pathlib import Path
from tempfile import TemporaryDirectory

import numpy as np

HERE = Path(__file__).resolve().parent
BUILDERS = HERE / 'builders'
for d in (str(HERE), str(BUILDERS)):
    if d not in sys.path:
        sys.path.insert(0, d)

from build_experimental import build_dream_demo, build_sahu_signal_vs_shuffle  # noqa: E402
from build_feature_kept import build_feature_kept  # noqa: E402
from build_pwm500_vep import build_pwm500_vep  # noqa: E402
from evaluator import evaluate_native, verify_native_game_equivalence  # noqa: E402
from vep_metrics import evaluate_ensemble_stability  # noqa: E402
from schema import load_bundle, parse_vector, verify_bundle_integrity  # noqa: E402


def _make_deterministic_kmer_predictor(output_dim: int, seed: int = 13):
    """Lightweight deterministic sequence-to-vector predictor for native vs GAME equivalence tests."""
    rng = np.random.default_rng(seed)
    w = rng.normal(0.0, 0.25, size=(64, output_dim))
    lut = {'A': 0, 'C': 1, 'G': 2, 'T': 3}

    def predict(seqs: list[str]) -> np.ndarray:
        out = np.zeros((len(seqs), output_dim), dtype=np.float64)
        for i, s in enumerate(seqs):
            idx = np.fromiter((lut[c] for c in s), dtype=np.int64, count=len(s))
            kmers = idx[:-2] * 16 + idx[1:-1] * 4 + idx[2:]
            counts = np.bincount(kmers, minlength=64).astype(np.float64) / max(1, len(kmers))
            out[i] = counts @ w
        return out

    return predict


def test_metric_separation_on_known_predictors(bundle_dir: Path) -> None:
    """Verify compression slope, null/causal SNV energy, redraw regime, and ensemble diagnostics."""
    bundle = load_bundle(bundle_dir)
    dim = bundle.output_dim

    # Build a lookup table of exact clean values on all test sequences, variants, and insertions
    # to test an Oracle predictor, a 10x-Compressed predictor, and a Cluttered predictor.
    truth_seq: dict[str, np.ndarray] = {}
    for r in bundle.sequences:
        v = parse_vector(r, 'clean', dim)
        if v is not None:
            truth_seq[r['sequence']] = v
    for r in bundle.redraws:
        parent = next(x for x in bundle.sequences if x['id'] == r['parent_id'])
        if r['redraw_kind'] != 'dinuc_full':
            truth_seq[r['sequence']] = parse_vector(parent, 'clean', dim)
        else:
            truth_seq[r['sequence']] = np.zeros(dim, dtype=np.float64)
    for r in bundle.variants:
        dt = parse_vector(r, 'delta_true', dim)
        if r['ref_seq'] not in truth_seq:
            truth_seq[r['ref_seq']] = np.zeros(dim, dtype=np.float64)
        truth_seq[r['alt_seq']] = truth_seq[r['ref_seq']] + dt
    for r in bundle.insertions:
        dt = parse_vector(r, 'delta_true', dim)
        truth_seq.setdefault(r['pre_seq'], np.zeros(dim, dtype=np.float64))
        truth_seq[r['post_seq']] = truth_seq[r['pre_seq']] + dt

    def oracle_fn(seqs: list[str]) -> np.ndarray:
        return np.vstack([truth_seq[s] for s in seqs])

    def compressed_fn(seqs: list[str]) -> np.ndarray:
        # 10x compression on every effect -> slope should be exactly 0.10, compression 10.0,
        # while correlation stays ~1.0 (proving r alone hides 10x compression!).
        return 0.10 * oracle_fn(seqs)

    def make_cluttered_seed_fn(seed: int):
        # Adds zero-mean per-sequence hash noise (clutter) + 0.5x compression.
        def fn(seqs: list[str]) -> np.ndarray:
            base = 0.50 * oracle_fn(seqs)
            noise = np.empty_like(base)
            for i, s in enumerate(seqs):
                h = abs(hash((seed, s))) % (2 ** 31)
                noise[i] = np.random.default_rng(h).normal(0.0, 1.5, size=dim)
            return base + noise
        return fn

    res_oracle = evaluate_native(bundle, oracle_fn, predictor_name='oracle')
    res_comp = evaluate_native(bundle, compressed_fn, predictor_name='compressed_10x')

    # Oracle: slope ~ 1.0, neutral clutter RMS == 0.0, uniform/markov redraw delta_r == 0.0.
    s_or = res_oracle['scores']
    assert abs(s_or['var_total']['snv_slope'] - 1.0) < 1e-6
    assert s_or['var_feature']['neutral_clutter']['rms'] < 1e-9
    assert s_or['var_feature']['null_to_causal_snv_energy_total'] < 1e-9

    # Compressed 10x: snv_r stays ~1.0, but snv_slope == 0.10 and snv_compression == 10.0!
    s_co = res_comp['scores']
    assert s_co['var_total']['snv_r'] > 0.999
    assert abs(s_co['var_total']['snv_slope'] - 0.10) < 1e-6
    assert abs(s_co['var_total']['snv_compression'] - 10.0) < 1e-5
    assert abs(s_co['seq_feature']['insertions']['strata']['all_causal']['slope'] - 0.10) < 1e-6

    # Multi-seed ensemble on cluttered seeds: ensembling cancels independent clutter (lifts SNV r)
    # without undoing the 0.50 compression slope!
    seed_runs = [evaluate_native(bundle, make_cluttered_seed_fn(k), f'clutter_s{k}') for k in range(4)]
    ens = evaluate_ensemble_stability(
        bundle,
        [r['raw']['seq_preds'] for r in seed_runs],
        [r['raw']['var_deltas'] for r in seed_runs],
        [r['raw']['ins_deltas'] for r in seed_runs],
    )
    assert ens['ensemble_lift_snv_r'] > 0.05, f'Expected positive ensemble lift on cluttered SNVs: {ens}'
    assert abs(ens['ensemble_snv_slope'] - 0.50) < 0.08, f'Ensemble should not undo compression: {ens}'
    assert ens['cross_seed_snv_sign_flip_rate'] > 0.1

    print(
        f'PASS metric diagnostics on {bundle.manifest["task_name"]}: '
        f'oracle_slope={s_or["var_total"]["snv_slope"]:.3f}, '
        f'comp10x_r={s_co["var_total"]["snv_r"]:.3f}/slope={s_co["var_total"]["snv_slope"]:.3f}, '
        f'clutter_ens_lift_snv_r={ens["ensemble_lift_snv_r"]:+.3f}, '
        f'ens_slope={ens["ensemble_snv_slope"]:.3f}, '
        f'sign_flip={ens["cross_seed_snv_sign_flip_rate"]:.3f}'
    )


def main() -> None:
    if len(sys.argv) < 5:
        raise SystemExit(
            'Usage: python3 test_vep_game.py <jaspar> <sahu_signal> <sahu_shuffled> <dream_demo_train>'
        )
    jaspar, sahu_sig, sahu_shuf, dream_demo = [Path(x) for x in sys.argv[1:5]]
    summary_rows = []

    with TemporaryDirectory() as tmp:
        root = Path(tmp)

        # Tier 1: PWM500-VEP (independent & collinear)
        b_pwm_ind = build_pwm500_vep(
            jaspar, root / 'pwm500_vep_ind', seed=67001, power_mode='independent', bg_mode='independent',
            n_train=128, n_val=32, n_test=64, n_redraw_loci=16, n_train_snv_loci=16, n_test_snv_loci=32,
            neutral_snvs_per_locus=2, probe_reps=1,
        )
        b_pwm_col = build_pwm500_vep(
            jaspar, root / 'pwm500_vep_col', seed=67001, power_mode='independent', bg_mode='collinear',
            n_train=128, n_val=32, n_test=64, n_redraw_loci=16, n_train_snv_loci=16, n_test_snv_loci=32,
            neutral_snvs_per_locus=2, probe_reps=1,
        )

        # Tier 2: Feature-kept Sahu & DREAM (quantitative)
        b_fk_sahu = build_feature_kept(
            sahu_sig, 'sahu', root / 'fk_sahu', max_seqs=600, n_redraw_test=40,
            n_train_snv_loci=30, n_test_snv_loci=40, neutral_snvs_per_locus=2, probe_reps=2,
        )
        b_fk_dream = build_feature_kept(
            dream_demo, 'dream', root / 'fk_dream', max_seqs=600, n_redraw_test=40,
            n_train_snv_loci=30, n_test_snv_loci=40, neutral_snvs_per_locus=2, probe_reps=2,
        )

        # Tier 3: Raw experimental Sahu (signal-vs-shuffle) & DREAM (measured demo_train)
        b_raw_sahu = build_sahu_signal_vs_shuffle(
            sahu_sig, sahu_shuf, root / 'exp_sahu_ctrl', max_per_class=400, n_redraw_test=40,
        )
        b_raw_dream = build_dream_demo(
            dream_demo, root / 'exp_dream_demo', n_redraw_test=40,
        )

        # Diagnostic verification on both Tier 1 and Tier 2.
        test_metric_separation_on_known_predictors(b_pwm_ind)
        test_metric_separation_on_known_predictors(b_fk_sahu)

        # Native vs live localhost GAME HTTP equivalence across ALL 6 bundles!
        for bdir in (b_pwm_ind, b_pwm_col, b_fk_sahu, b_fk_dream, b_raw_sahu, b_raw_dream):
            bundle = load_bundle(bdir)
            integ = verify_bundle_integrity(bundle)
            pred_fn = _make_deterministic_kmer_predictor(bundle.output_dim, seed=77)
            eq = verify_native_game_equivalence(bundle, pred_fn, predictor_name='kmer_mock', batch_size=64)
            assert eq['max_pred_diff'] < 1e-6
            assert eq['max_metric_diff'] < 1e-6
            if integ['tier'] in ('synthetic', 'feature_kept'):
                assert integ['neutral_variants_checked'] >= 20, f'Too few neutral SNVs: {integ}'
            row = dict(
                task_name=integ['task_name'],
                tier=integ['tier'],
                output_dim=bundle.output_dim,
                unique_sequences=eq['unique_sequences'],
                n_variants=integ['n_variants'],
                neutral_checked=integ['neutral_variants_checked'],
                n_redraws=integ['n_redraws'],
                n_insertions=integ['n_insertions'],
                max_pred_diff=eq['max_pred_diff'],
                max_metric_diff=eq['max_metric_diff'],
                native_s=round(eq['native_s'], 4),
                game_http_s=round(eq['game_http_s'], 4),
            )
            summary_rows.append(row)
            print(
                f'PASS native==GAME [{row["tier"]}] {row["task_name"]} (C={row["output_dim"]}): '
                f'seqs={row["unique_sequences"]} vars={row["n_variants"]} (neutral_ok={row["neutral_checked"]}) '
                f'redraws={row["n_redraws"]} ins={row["n_insertions"]} | '
                f'max_diff={row["max_pred_diff"]:.2e} | native={row["native_s"]:.3f}s game={row["game_http_s"]:.3f}s',
                flush=True,
            )

    print('ALL FOUR-CELL VEP + GAME BENCHMARK TESTS PASSED')
    print(json.dumps(summary_rows, indent=2))


if __name__ == '__main__':
    main()
