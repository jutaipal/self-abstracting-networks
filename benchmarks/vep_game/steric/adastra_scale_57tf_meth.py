"""Scale-up: Complete 57-TF 40N HT-SELEX + matched CpG-methylated mHT-SELEX -> human ADASTRA ASB VEP.

Extends `adastra_scale_35tf.py` to all 57 human TFs in the ENA PRJEB9797 (Yin et al., Science 2017)
x ADASTRA BillCipher diploid (mean_BAD <= 1.05, FDR < 0.05) overlap, using the updated pure in vitro
`TFin3D` pipeline (`2bd10b1`: clonal PCR dedup on L >= 20, matched-tube C1 background, 1st-order
Markov dinucleotide matched-null seed fallback, and shift-aware PFM correlation ProBound drift guard).

Two modes:
  - `--mode unmeth`: Seeds from `adastra_scale_35tf_results.json`, upgrades the 4 TFs impacted by
    unmatched-ZeroCycle / PCR-dup / CpG-drift seeding (`CDX2_40n`, `JUND_40n`, `ATF7_40n`, `MEF2B_40n`),
    and evaluates all 22 remaining unmethylated 40N TFs (`57` TFs total across 16 DBD families).
  - `--mode meth`: Evaluates matched-tube CpG-methylated `mHT-SELEX` (`c1+c4`) across CpG-consensus
    human TFs on the exact same diploid ADASTRA SNVs, computing paired `meth` vs. `unmeth` deltas
    overall and stratified by Yin et al. (2017) MethylPlus vs. MethylMinus biology.
"""
from __future__ import annotations

import argparse
import csv
import glob
import json
import sys
from pathlib import Path

import numpy as np
from scipy.stats import binomtest, wilcoxon

HERE = Path(__file__).resolve().parent
if str(HERE) not in sys.path:
    sys.path.insert(0, str(HERE))

from adastra_b1_expanded import _summarize_group, run_one  # noqa: E402

FAMILIES = {
    'CEBPB': 'bZIP', 'CREB1': 'bZIP', 'ATF7': 'bZIP', 'MAX': 'bHLH', 'USF1': 'bHLH',
    'EGR1': 'C2H2', 'GABPA': 'ETS', 'SRF': 'MADS', 'ELF1': 'ETS', 'FOXA1': 'Forkhead',
    'TBX21': 'T-box', 'HNF4A': 'NR', 'YY1': 'C2H2', 'JUN': 'bZIP',
    'NR3C1': 'NR', 'RARA': 'NR', 'MEF2B': 'MADS', 'NR2F1': 'NR', 'ATF2': 'bZIP',
    'FLI1': 'ETS', 'FOXA2': 'Forkhead', 'ESR1': 'NR', 'SNAI2': 'C2H2', 'IRF4': 'IRF',
    'NFIC': 'CTF/NFI', 'OLIG2': 'bHLH', 'CDX2': 'Homeodomain', 'NR2C1': 'NR',
    'SP1': 'C2H2', 'JUND': 'bZIP', 'SCRT2': 'C2H2', 'GATA3': 'GATA', 'OTX2': 'Homeodomain',
    'FOXP1': 'Forkhead', 'GATA2': 'GATA',
    'ERG': 'ETS', 'ATF3': 'bZIP', 'TBX3': 'T-box', 'MEIS2': 'Homeodomain', 'RXRA': 'NR',
    'RFX1': 'RFX', 'GATA6': 'GATA', 'RUNX3': 'Runt', 'E2F1': 'E2F', 'GATA4': 'GATA',
    'KLF5': 'C2H2', 'CLOCK': 'bHLH', 'KLF11': 'C2H2', 'RFX5': 'RFX', 'CEBPG': 'bZIP',
    'TEAD1': 'TEA', 'MYOD1': 'bHLH', 'ETV5': 'ETS', 'MAFG': 'bZIP', 'RXRB': 'NR',
    'SP2': 'C2H2', 'SIX2': 'Homeodomain',
}

UPGRADE_TAGS = {'CDX2_40n', 'JUND_40n', 'ATF7_40n', 'MEF2B_40n'}

FASTQ_DIRS = [
    Path('/tmp/ena_htselex/40n_57tf'),
    Path('/tmp/ena_htselex/40n_scale'),
    Path('/tmp/ena_htselex/40n'),
]


def _find_fastq_pair(tf: str, methylated: bool) -> tuple[Path, Path] | None:
    suf = 'meth' if methylated else '40n'
    for d in FASTQ_DIRS:
        c1s = sorted(glob.glob(str(d / f'{tf}_{suf}_c1_*.fastq.gz')))
        c4s = sorted(glob.glob(str(d / f'{tf}_{suf}_c4_*.fastq.gz')))
        if c1s and c4s:
            return Path(c1s[0]), Path(c4s[0])
    return None


def _save(out_dir: Path, stem: str, state: dict) -> None:
    out_dir.mkdir(parents=True, exist_ok=True)
    (out_dir / f'{stem}.json').write_text(json.dumps(state, indent=2))
    rows = [r for e in state['per_run'] for r in e['rows']] + state.get('group_summaries', [])
    if rows:
        fnames: list[str] = []
        for r in rows:
            for k in r.keys():
                if k not in fnames:
                    fnames.append(k)
        with (out_dir / f'{stem}.tsv').open('w', newline='') as f:
            w = csv.DictWriter(f, fieldnames=fnames, delimiter='\t')
            w.writeheader()
            w.writerows(rows)


def _paired_test(runs: list[dict], m_a: str, m_b: str, active_only: bool = False) -> dict:
    diffs = []
    for e in runs:
        if active_only and not e.get('active_steps'):
            continue
        rm = {r['model']: r for r in e['rows']}
        va = rm.get(m_a, {}).get('auroc_all')
        vb = rm.get(m_b, {}).get('auroc_all')
        if va is not None and vb is not None:
            diffs.append(va - vb)
    if len(diffs) < 3:
        return {}
    wins = sum(1 for d in diffs if d > 0)
    nz = [d for d in diffs if abs(d) > 1e-9]
    return dict(
        n=len(diffs),
        wins=wins,
        mean_delta=round(float(np.mean(diffs)), 4),
        sign_p=round(float(binomtest(wins, len(diffs)).pvalue), 6),
        wilcoxon_p=round(float(wilcoxon(nz).pvalue), 6) if len(nz) >= 3 else None,
    )


def run_unmeth(args: argparse.Namespace, overlap: list[dict]) -> None:
    stem = 'adastra_scale_57tf_results'
    out_json = args.out_dir / f'{stem}.json'
    if out_json.exists():
        state = json.loads(out_json.read_text())
    else:
        base35 = json.loads(args.base_35_json.read_text())
        # Keep the 31 healthy 35-TF entries; re-run the 4 artifact/dup TFs with the upgraded TFin3D guard
        kept = [e for e in base35['per_run'] if e['tag'] not in UPGRADE_TAGS]
        state = dict(per_run=kept, group_summaries=[], paired_tests={}, upgraded_tags=sorted(UPGRADE_TAGS))

    done = {e['tag'] for e in state['per_run']}
    # Process upgrade tags first, then remaining overlap TFs in SNV order
    by_tf = {x['tf']: x for x in overlap}
    ordered_tfs = [t.replace('_40n', '') for t in sorted(UPGRADE_TAGS)] + [
        x['tf'] for x in overlap if f"{x['tf']}_40n" not in UPGRADE_TAGS
    ]

    n_ran = 0
    for tf in ordered_tfs:
        tag = f'{tf}_40n'
        if tag in done:
            continue
        if args.batch_size > 0 and n_ran >= args.batch_size:
            break
        pair = _find_fastq_pair(tf, methylated=False)
        if pair is None:
            print(f'Skipping {tag}: missing FASTQs', flush=True)
            continue
        item = by_tf.get(tf)
        adastra_tf = item['adastra_tf'] if item else f'{tf}_HUMAN'
        c1, c4 = pair
        spec = dict(
            tag=tag,
            tf=tf,
            adastra_tf=adastra_tf,
            family=FAMILIES.get(tf, 'Other'),
            read_len_tag='40N',
            methylated=False,
            cpg_family_prior=False,
            c1=str(c1),
            c4=str(c4),
            bg=str(c1),  # matched-tube C1 eliminates cross-batch ZeroCycle drift
        )
        try:
            entry = run_one(spec, args.adastra_zip, args.seq_cache, max_snvs=args.max_snvs, max_reads=args.max_reads)
            state['per_run'].append(entry)
            done.add(tag)
            n_ran += 1
            _save(args.out_dir, stem, state)
        except Exception as exc:
            print(f'ERROR on {tag}: {exc}', flush=True)

    all_runs = state['per_run']
    cpg_runs = [e for e in all_runs if e.get('has_cpg_consensus')]
    non_cpg_runs = [e for e in all_runs if not e.get('has_cpg_consensus')]
    matched_hoco = [
        e for e in all_runs
        if any(r['model'] == 'hocomoco_v11_ref_chip' and r.get('auroc_all') is not None for r in e['rows'])
    ]
    gs = []
    for label, subset in (
        ('MACRO_ALL_40N', all_runs),
        ('MACRO_MATCHED_HOCOMOCO', matched_hoco),
        ('MACRO_CPG_40N', cpg_runs),
        ('MACRO_NON_CPG_40N', non_cpg_runs),
    ):
        if subset:
            srows = _summarize_group(label, [r for e in subset for r in e['rows']])
            gs.extend(srows)
            print(f'\n=== {label} ({len(subset)} TFs, {sum(e["n_snvs"] for e in subset)} SNVs) ===', flush=True)
            for r in srows:
                print(
                    f"  {r['model']:28s} | all={r['auroc_all']} rho={r['spearman_all']} | "
                    f"t25: c={r['conc_top25']} a={r['auroc_top25']} | dir: a={r['auroc_direct']}",
                    flush=True,
                )

    state['group_summaries'] = gs
    state['paired_tests'] = dict(
        pb_sparse_vs_pb_mono_active=_paired_test(all_runs, 'probound_admc2_sparse_Zsnv', 'probound_mono_Zsnv', active_only=True),
        pb_sparse_vs_pb_mono_all=_paired_test(all_runs, 'probound_admc2_sparse_Zsnv', 'probound_mono_Zsnv', active_only=False),
        pb_sparse_vs_ms_mono_all=_paired_test(all_runs, 'probound_admc2_sparse_Zsnv', 'motifscan_mono_Zsnv', active_only=False),
        pb_dense_vs_ms_mono_all=_paired_test(all_runs, 'probound_dense_adm_Zsnv', 'motifscan_mono_Zsnv', active_only=False),
        pb_sparse_vs_pb_dense_active=_paired_test(all_runs, 'probound_admc2_sparse_Zsnv', 'probound_dense_adm_Zsnv', active_only=True),
        pb_sparse_vs_hoco_matched=_paired_test(matched_hoco, 'probound_admc2_sparse_Zsnv', 'hocomoco_v11_ref_chip', active_only=False),
        pb_dense_vs_hoco_matched=_paired_test(matched_hoco, 'probound_dense_adm_Zsnv', 'hocomoco_v11_ref_chip', active_only=False),
    )
    print('\n=== PAIRED SIGNIFICANCE TESTS (UNMETH) ===', flush=True)
    for k, v in state['paired_tests'].items():
        print(f'  {k:32s}: {v}', flush=True)
    _save(args.out_dir, stem, state)


def run_meth(args: argparse.Namespace, overlap: list[dict]) -> None:
    stem = 'adastra_mhtselex_paired_results'
    out_json = args.out_dir / f'{stem}.json'
    if out_json.exists():
        state = json.loads(out_json.read_text())
    else:
        state = dict(per_run=[], group_summaries=[], paired_vs_unmeth={})

    done = {e['tag'] for e in state['per_run']}
    by_tf = {x['tf']: x for x in overlap}

    # Find every TF with a downloaded meth c1+c4 pair
    avail_tfs = [x['tf'] for x in overlap if _find_fastq_pair(x['tf'], methylated=True) is not None]
    n_ran = 0
    for tf in avail_tfs:
        tag = f'{tf}_40n_meth'
        if tag in done:
            continue
        if args.batch_size > 0 and n_ran >= args.batch_size:
            break
        pair = _find_fastq_pair(tf, methylated=True)
        if pair is None:
            continue
        item = by_tf[tf]
        c1, c4 = pair
        spec = dict(
            tag=tag,
            tf=tf,
            adastra_tf=item['adastra_tf'],
            family=FAMILIES.get(tf, 'Other'),
            read_len_tag='40N_mSELEX',
            methylated=True,
            cpg_family_prior=True,
            c1=str(c1),
            c4=str(c4),
            bg=str(c1),
        )
        try:
            entry = run_one(spec, args.adastra_zip, args.seq_cache, max_snvs=args.max_snvs, max_reads=args.max_reads)
            state['per_run'].append(entry)
            done.add(tag)
            n_ran += 1
            _save(args.out_dir, stem, state)
        except Exception as exc:
            print(f'ERROR on {tag}: {exc}', flush=True)

    meth_runs = state['per_run']
    gs = _summarize_group('MACRO_ALL_METH', [r for e in meth_runs for r in e['rows']]) if meth_runs else []
    state['group_summaries'] = gs
    print(f'\n=== MACRO_ALL_METH ({len(meth_runs)} TFs, {sum(e["n_snvs"] for e in meth_runs)} SNVs) ===', flush=True)
    for r in gs:
        print(
            f"  {r['model']:28s} | all={r['auroc_all']} rho={r['spearman_all']} | "
            f"t25: c={r['conc_top25']} a={r['auroc_top25']} | dir: a={r['auroc_direct']}",
            flush=True,
        )

    # Compare paired meth vs unmeth if 57-TF unmeth results exist
    unmeth_path = args.out_dir / 'adastra_scale_57tf_results.json'
    if unmeth_path.exists() and meth_runs:
        u_map = {e['tf']: {r['model']: r for r in e['rows']} for e in json.loads(unmeth_path.read_text())['per_run']}
        paired_summary = {}
        for model in ('motifscan_mono_Zsnv', 'probound_mono_Zsnv', 'probound_admc2_sparse_Zsnv', 'probound_dense_adm_Zsnv'):
            diffs = []
            per_tf = []
            for e in meth_runs:
                tf = e['tf']
                if tf not in u_map:
                    continue
                rm = {r['model']: r for r in e['rows']}
                vm = rm.get(model, {}).get('auroc_all')
                vu = u_map[tf].get(model, {}).get('auroc_all')
                if vm is not None and vu is not None:
                    diffs.append(vm - vu)
                    per_tf.append((round(vm - vu, 4), tf, round(vu, 4), round(vm, 4)))
            if len(diffs) >= 3:
                nz = [d for d in diffs if abs(d) > 1e-9]
                wins = sum(1 for d in diffs if d > 0)
                paired_summary[model] = dict(
                    n=len(diffs),
                    meth_wins=wins,
                    mean_delta=round(float(np.mean(diffs)), 4),
                    sign_p=round(float(binomtest(wins, len(diffs)).pvalue), 6),
                    wilcoxon_p=round(float(wilcoxon(nz).pvalue), 6) if len(nz) >= 3 else None,
                    top_gains=sorted(per_tf, reverse=True)[:5],
                    top_drops=sorted(per_tf)[:5],
                )
        state['paired_vs_unmeth'] = paired_summary
        print('\n=== PAIRED mHT-SELEX vs UNMETHYLATED HT-SELEX ===', flush=True)
        for k, v in paired_summary.items():
            print(f'  {k:28s}: n={v["n"]} wins={v["meth_wins"]} mean_d={v["mean_delta"]:+.4f} wilc_p={v["wilcoxon_p"]}', flush=True)
            print(f'    top_gains: {v["top_gains"]}', flush=True)
            print(f'    top_drops: {v["top_drops"]}', flush=True)
    _save(args.out_dir, stem, state)


def main() -> None:
    p = argparse.ArgumentParser(description='57-TF 40N HT-SELEX + matched mHT-SELEX -> ADASTRA ASB VEP')
    p.add_argument('--mode', choices=['unmeth', 'meth'], required=True)
    p.add_argument('--overlap-json', type=Path, default=Path('/home/antigravity/steric_run/ena_40n/all_adastra_40n_overlap.json'))
    p.add_argument('--base-35-json', type=Path, default=HERE / 'adastra_scale_35tf_results.json')
    p.add_argument('--adastra-zip', type=Path, default=Path('/home/antigravity/steric_run/adastra/adastra.cltf.bill_cipher.zip'))
    p.add_argument('--seq-cache', type=Path, default=Path('/home/antigravity/steric_run/adastra/hg38_flanks_51bp.json'))
    p.add_argument('--out-dir', type=Path, default=Path('/home/antigravity/steric_run/results/adastra_57tf'))
    p.add_argument('--max-snvs', type=int, default=400)
    p.add_argument('--max-reads', type=int, default=10000)
    p.add_argument('--batch-size', type=int, default=5)
    args = p.parse_args()

    overlap = json.loads(args.overlap_json.read_text())
    if args.mode == 'unmeth':
        run_unmeth(args, overlap)
    else:
        run_meth(args, overlap)


if __name__ == '__main__':
    main()
