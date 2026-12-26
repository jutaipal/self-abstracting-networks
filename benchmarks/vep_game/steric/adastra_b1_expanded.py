"""Option B1: Expanded 15-TF real human ADASTRA ASB VEP + 40N vs 20N + CpG methylation analysis.

Tests two mechanistic hypotheses surfaced in the 5-TF 20N pilot (Section 6):
  - B1a (CpG methylation assay mismatch): Does the in vitro -> in vivo dinucleotide drop seen on
    CEBPB generalize across CpG-motif human TFs (CEBPB, CREB1, ATF7, MAX, USF1, EGR1, GABPA) vs.
    non-CpG TFs (SRF, ELF1, FOXA1, TBX21, HNF4A, YY1, JUN, SPI1)? Also tests Yin et al. (2017)
    CpG-methylated `mHT-SELEX` directly on CEBPB!
  - B1b (40N vs 20N SELEX read length): Do 40N HT-SELEX reads (PRJEB9797; Yin et al., Science 2017)
    eliminate ProBound's L=20 sliding-window bottleneck on wide motifs (e.g. SRF W=18) compared to
    20N reads (PRJEB3289; Jolma et al., Cell 2013) on the exact same ADASTRA SNVs?

All in vitro models see zero human genomic DNA, ChIP-seq, or ASB labels during fitting.
Saves incremental JSON/TSV after every TF and supports `--resume`.
"""
from __future__ import annotations

import argparse
import csv
import json
import sys
import time
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
if str(HERE) not in sys.path:
    sys.path.insert(0, str(HERE))

from adastra_asb_vep import (  # noqa: E402
    BASES,
    _encode_seq_file,
    build_motifscan_energies,
    encode_strings,
    evaluate_predictions,
    fetch_hg38_flanks,
    learn_canonical_selex_motif,
    load_adastra_diploid_snvs,
    refine_selex_energy_fastread,
    score_partition_Z,
)

D40 = Path('/tmp/ena_htselex/40n')
ZERO_40N = D40 / 'ZeroCycle_40N_ERR1895653.fastq.gz'
ZERO_20N = Path('/tmp/ena_htselex/ZeroCycle_ERR195790.fastq.gz')


def get_tf_specs() -> list[dict]:
    t40 = json.loads(Path('/tmp/ena_htselex/tfs_40n.json').read_text())
    meta = [
        ('CEBPB', 'CEBPB_HUMAN', 'bZIP', True),
        ('CREB1', 'CREB1_HUMAN', 'bZIP', True),
        ('ATF7', 'ATF7_HUMAN', 'bZIP', True),
        ('MAX', 'MAX_HUMAN', 'bHLH', True),
        ('USF1', 'USF1_HUMAN', 'bHLH', True),
        ('EGR1', 'EGR1_HUMAN', 'C2H2', True),
        ('GABPA', 'GABPA_HUMAN', 'ETS', True),
        ('SRF', 'SRF_HUMAN', 'MADS', False),
        ('ELF1', 'ELF1_HUMAN', 'ETS', False),
        ('FOXA1', 'FOXA1_HUMAN', 'Forkhead', False),
        ('TBX21', 'TBX21_HUMAN', 'T-box', False),
        ('HNF4A', 'HNF4A_HUMAN', 'NR', False),
        ('YY1', 'TYY1_HUMAN', 'C2H2', False),
        ('JUN', 'JUN_HUMAN', 'bZIP', False),
    ]
    specs = []
    for tf, atf, fam, has_cpg in meta:
        d = t40[tf]
        specs.append(dict(
            tag=f'{tf}_40n',
            tf=tf,
            adastra_tf=atf,
            family=fam,
            read_len_tag='40N',
            methylated=False,
            cpg_family_prior=has_cpg,
            c1=str(D40 / f'{tf}_40n_c1_{d["c1_acc"]}.fastq.gz'),
            c4=str(D40 / f'{tf}_40n_c4_{d["c4_acc"]}.fastq.gz'),
            bg=str(ZERO_40N),
        ))
    # Explicit methylated mHT-SELEX control for CEBPB (Yin et al. Science 2017)!
    specs.append(dict(
        tag='CEBPB_40n_meth',
        tf='CEBPB',
        adastra_tf='CEBPB_HUMAN',
        family='bZIP',
        read_len_tag='40N_mSELEX',
        methylated=True,
        cpg_family_prior=True,
        c1=str(D40 / 'CEBPB_meth_c1_ERR1002402.fastq.gz'),
        c4=str(D40 / 'CEBPB_meth_c4_ERR1002408.fastq.gz'),
        bg=str(ZERO_40N),
    ))
    # Include SPI1 20N (ETS, non-CpG) for full 15-TF coverage
    specs.append(dict(
        tag='SPI1_20n',
        tf='SPI1',
        adastra_tf='SPI1_HUMAN',
        family='ETS',
        read_len_tag='20N',
        methylated=False,
        cpg_family_prior=False,
        c1='/tmp/ena_htselex/SPI1_c1_ERR193742.fastq.gz',
        c4='/tmp/ena_htselex/SPI1_ERR193745.fastq.gz',
        bg=str(ZERO_20N),
    ))
    return specs


def _save_state(out_dir: Path, state: dict) -> None:
    out_dir.mkdir(parents=True, exist_ok=True)
    out_json = out_dir / 'adastra_b1_15tf_results.json'
    out_tsv = out_dir / 'adastra_b1_15tf_results.tsv'
    out_json.write_text(json.dumps(state, indent=2))
    rows = []
    for entry in state['per_run']:
        rows.extend(entry['rows'])
    rows.extend(state.get('group_summaries', []))
    if rows:
        fnames = []
        for r in rows:
            for k in r.keys():
                if k not in fnames:
                    fnames.append(k)
        with out_tsv.open('w', newline='') as f:
            w = csv.DictWriter(f, fieldnames=fnames, delimiter='\t')
            w.writeheader()
            w.writerows(rows)


def _summarize_group(label: str, rows: list[dict]) -> list[dict]:
    by_m: dict[str, list[dict]] = {}
    for r in rows:
        by_m.setdefault(r['model'], []).append(r)
    metrics = [
        'auroc_all', 'spearman_all', 'conc_top25', 'auroc_top25', 'spearman_top25',
        'conc_direct', 'auroc_direct', 'spearman_direct', 'fit_s',
    ]
    out = []
    for mname, mrows in by_m.items():
        agg = dict(
            tag=label, tf=label, family=f'{len(mrows)}_TFs', read_len_tag='AGG',
            width=0, consensus='', has_cpg_consensus=False, has_cpg_active_step=False,
            n_active_steps=0, model=mname, n_eval=sum(r['n_eval'] for r in mrows),
            n_top25=sum(r['n_top25'] for r in mrows), n_direct=sum(r['n_direct'] for r in mrows),
        )
        for k in metrics:
            vals = [r[k] for r in mrows if r[k] is not None]
            agg[k] = round(float(np.mean(vals)), 4) if vals else None
        out.append(agg)
    return out


def run_one(spec: dict, adastra_zip: Path, cache_path: Path, max_snvs: int = 400, max_reads: int = 10000) -> dict:
    tag = spec['tag']
    print(f'\n=== {tag} ({spec["family"]}, {spec["read_len_tag"]}) ===', flush=True)
    snvs = load_adastra_diploid_snvs(adastra_zip, spec['adastra_tf'], max_snvs=max_snvs)
    seq_cache = fetch_hg38_flanks(snvs, cache_path, flank=25)

    kept, ref_seqs, alt_seqs = [], [], []
    for r in snvs:
        s = seq_cache.get(f"{r['chrom']}:{r['pos']}")
        if not s or len(s) != 51 or any(c not in BASES for c in s) or s[25] != r['ref']:
            continue
        kept.append(r)
        ref_seqs.append(s)
        alt_seqs.append(s[:25] + r['alt'] + s[26:])

    ref_arr_51 = encode_strings(ref_seqs)
    alt_arr_51 = encode_strings(alt_seqs)
    y_dir = np.array([r['y_dir'] for r in kept], dtype=np.int32)
    es_signed = np.array([r['es_signed'] for r in kept], dtype=np.float64)
    is_direct = np.array([r['is_direct_hocomoco'] for r in kept], dtype=bool)
    hocomoco_fc = np.array([r['hocomoco_fc'] for r in kept], dtype=np.float64)

    # Pure in vitro canonical motif discovery (max_reads=15000 = 600k bp of 40N reads, ~2x faster autoseed)
    t0 = time.perf_counter()
    ms_res = learn_canonical_selex_motif(Path(spec['c4']), Path(spec['bg']), max_reads=15000)
    t_ms = time.perf_counter() - t0
    eps_ms_mono, eps_ms_din, active_steps = build_motifscan_energies(ms_res)
    W = ms_res['width']
    cons = ms_res['consensus']
    has_cpg_cons = ('CG' in cons)
    has_cpg_active = any(cons[j:j + 2] == 'CG' for j in active_steps if j + 1 < len(cons))

    lo, hi = 25 - (W - 1), 25 + W
    ref_arr_snv = ref_arr_51[:, lo:hi]
    alt_arr_snv = alt_arr_51[:, lo:hi]

    c1_reads = _encode_seq_file(Path(spec['c1']), max_reads=max_reads)
    c4_reads = _encode_seq_file(Path(spec['c4']), max_reads=max_reads)
    L_read = c1_reads.shape[1]
    scale_win = max(1e-3, W / max(1, L_read - W + 1))

    z_bg_ms, _ = score_partition_Z(c1_reads[:2000], eps_ms_mono, 1e-12)
    alpha_ns_ms = float(np.median(np.exp(z_bg_ms)) * 2.0 * scale_win)
    z_bg_ms_d, _ = score_partition_Z(c1_reads[:2000], eps_ms_mono, 1e-12, eps_ms_din, active_steps)
    alpha_ns_ms_d = float(np.median(np.exp(z_bg_ms_d)) * 2.0 * scale_win)

    print(
        f'  SNVs={len(kept)} (direct={int(is_direct.sum())}) | L_read={L_read} W={W} cons={cons} '
        f'active={active_steps} cpg_cons={has_cpg_cons} cpg_act={has_cpg_active} ms_t={t_ms:.1f}s',
        flush=True,
    )

    rounds_2 = [(1, c1_reads), (4, c4_reads)]
    t0 = time.perf_counter()
    pb_mono = refine_selex_energy_fastread(
        rounds_2, ms_res['counts'], active_dinuc_steps=[], l2_mono=1e-3, n_iters=25, max_reads_per_round=max_reads
    )
    t_pb_mono = time.perf_counter() - t0

    t0 = time.perf_counter()
    pb_sparse = refine_selex_energy_fastread(
        rounds_2, ms_res['counts'], active_dinuc_steps=active_steps, l2_mono=1e-3, l2_dinuc=2e-3, n_iters=25, max_reads_per_round=max_reads
    )
    t_pb_sparse = time.perf_counter() - t0

    t0 = time.perf_counter()
    pb_dense = refine_selex_energy_fastread(
        rounds_2, ms_res['counts'], active_dinuc_steps=list(range(W - 1)), l2_mono=1e-3, l2_dinuc=2e-3, n_iters=25, max_reads_per_round=max_reads
    )
    t_pb_dense = time.perf_counter() - t0

    models = [
        ('motifscan_mono_max', eps_ms_mono, None, None, alpha_ns_ms, 'max', t_ms),
        ('motifscan_mono_Zsnv', eps_ms_mono, None, None, alpha_ns_ms, 'Z', t_ms),
        ('motifscan_admc2_max', eps_ms_mono, eps_ms_din, active_steps, alpha_ns_ms_d, 'max', t_ms),
        ('motifscan_admc2_Zsnv', eps_ms_mono, eps_ms_din, active_steps, alpha_ns_ms_d, 'Z', t_ms),
        ('probound_mono_max', pb_mono['eps_mono'], None, None, pb_mono['alpha_ns'] * scale_win, 'max', t_pb_mono),
        ('probound_mono_Zsnv', pb_mono['eps_mono'], None, None, pb_mono['alpha_ns'] * scale_win, 'Z', t_pb_mono),
        ('probound_admc2_sparse_max', pb_sparse['eps_mono'], pb_sparse['eps_dinuc'], active_steps, pb_sparse['alpha_ns'] * scale_win, 'max', t_pb_sparse),
        ('probound_admc2_sparse_Zsnv', pb_sparse['eps_mono'], pb_sparse['eps_dinuc'], active_steps, pb_sparse['alpha_ns'] * scale_win, 'Z', t_pb_sparse),
        ('probound_dense_adm_Zsnv', pb_dense['eps_mono'], pb_dense['eps_dinuc'], list(range(W - 1)), pb_dense['alpha_ns'] * scale_win, 'Z', t_pb_dense),
    ]

    rows = []
    for mname, em, ed, steps, ans, mode, fit_s in models:
        lz_ref, max_ref = score_partition_Z(ref_arr_snv, em, ans, ed, steps)
        lz_alt, max_alt = score_partition_Z(alt_arr_snv, em, ans, ed, steps)
        delta = (lz_alt - lz_ref) if mode == 'Z' else (max_alt - max_ref)
        ev = evaluate_predictions(delta, y_dir, es_signed, is_direct)
        row = dict(
            tag=tag, tf=spec['tf'], family=spec['family'], read_len_tag=spec['read_len_tag'],
            width=W, consensus=cons, has_cpg_consensus=has_cpg_cons, has_cpg_active_step=has_cpg_active,
            n_active_steps=len(active_steps), model=mname, fit_s=round(float(fit_s), 2), **ev,
        )
        rows.append(row)
        print(
            f"  {mname:28s} | all={row['auroc_all']} rho={row['spearman_all']} | "
            f"t25: c={row['conc_top25']} a={row['auroc_top25']} | "
            f"dir: c={row['conc_direct']} a={row['auroc_direct']} r={row['spearman_direct']} | {row['fit_s']}s",
            flush=True,
        )

    ev_hoc = evaluate_predictions(hocomoco_fc, y_dir, es_signed, is_direct)
    row_hoc = dict(
        tag=tag, tf=spec['tf'], family=spec['family'], read_len_tag=spec['read_len_tag'],
        width=W, consensus=cons, has_cpg_consensus=has_cpg_cons, has_cpg_active_step=has_cpg_active,
        n_active_steps=len(active_steps), model='hocomoco_v11_ref_chip', fit_s=0.0, **ev_hoc,
    )
    rows.append(row_hoc)
    print(
        f"  {'hocomoco_v11_ref_chip':28s} | all={row_hoc['auroc_all']} rho={row_hoc['spearman_all']} | "
        f"t25: c={row_hoc['conc_top25']} a={row_hoc['auroc_top25']} | "
        f"dir: c={row_hoc['conc_direct']} a={row_hoc['auroc_direct']} r={row_hoc['spearman_direct']}",
        flush=True,
    )
    return dict(
        tag=tag, tf=spec['tf'], family=spec['family'], read_len_tag=spec['read_len_tag'],
        methylated=spec['methylated'], width=W, consensus=cons, active_steps=active_steps,
        has_cpg_consensus=has_cpg_cons, has_cpg_active_step=has_cpg_active,
        n_snvs=len(kept), n_direct=int(is_direct.sum()), rows=rows,
    )


def main() -> None:
    p = argparse.ArgumentParser(description='B1: Expanded 15-TF ADASTRA ASB VEP + 40N + CpG analysis')
    p.add_argument('--adastra-zip', type=Path, default=Path('/tmp/adastra/adastra.cltf.bill_cipher.zip'))
    p.add_argument('--seq-cache', type=Path, default=Path('/tmp/adastra/hg38_flanks_51bp.json'))
    p.add_argument('--out-dir', type=Path, default=HERE)
    p.add_argument('--max-snvs', type=int, default=400)
    p.add_argument('--max-reads', type=int, default=10000)
    p.add_argument('--batch-size', type=int, default=0, help='Max new TFs to run in this invocation (0 = all)')
    p.add_argument('--no-resume', action='store_true')
    args = p.parse_args()

    out_json = args.out_dir / 'adastra_b1_15tf_results.json'
    state = (
        json.loads(out_json.read_text())
        if (not args.no_resume and out_json.exists())
        else dict(per_run=[], group_summaries=[])
    )
    done = {e['tag'] for e in state['per_run']}

    n_ran = 0
    for spec in get_tf_specs():
        if not args.no_resume and spec['tag'] in done:
            print(f"Skipping {spec['tag']} (cached)", flush=True)
            continue
        if args.batch_size > 0 and n_ran >= args.batch_size:
            break
        if not (Path(spec['c1']).exists() and Path(spec['c4']).exists()):
            print(f"Skipping {spec['tag']}: missing FASTQ", flush=True)
            continue
        entry = run_one(spec, args.adastra_zip, args.seq_cache, max_snvs=args.max_snvs, max_reads=args.max_reads)
        state['per_run'].append(entry)
        n_ran += 1
        _save_state(args.out_dir, state)

    # Compute macro summaries: All 15 unmethylated TFs, 14 40N TFs, CpG-consensus TFs, Non-CpG TFs
    unmeth = [e for e in state['per_run'] if not e['methylated']]
    only40 = [e for e in unmeth if e['read_len_tag'] == '40N']
    cpg_runs = [e for e in unmeth if e['has_cpg_consensus']]
    non_cpg_runs = [e for e in unmeth if not e['has_cpg_consensus']]

    groups = [
        ('MACRO_ALL_UNMETH', [r for e in unmeth for r in e['rows']]),
        ('MACRO_40N_ONLY', [r for e in only40 for r in e['rows']]),
        ('MACRO_CPG_CONSENSUS', [r for e in cpg_runs for r in e['rows']]),
        ('MACRO_NON_CPG', [r for e in non_cpg_runs for r in e['rows']]),
    ]
    gs = []
    for label, grows in groups:
        if not grows:
            continue
        srows = _summarize_group(label, grows)
        gs.extend(srows)
        print(f'\n=== {label} ===', flush=True)
        for r in srows:
            print(
                f"  {r['model']:28s} ({r['family']:6s}) | all={r['auroc_all']} rho={r['spearman_all']} | "
                f"t25: c={r['conc_top25']} a={r['auroc_top25']} r={r['spearman_top25']} | "
                f"dir: c={r['conc_direct']} a={r['auroc_direct']} r={r['spearman_direct']}",
                flush=True,
            )
    state['group_summaries'] = gs
    _save_state(args.out_dir, state)
    print('\nSaved adastra_b1_15tf_results.json and .tsv', flush=True)


if __name__ == '__main__':
    main()
