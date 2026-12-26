"""Scale-up: Zero-shot 40N HT-SELEX -> real human ADASTRA BillCipher ASB VEP across 35 diverse human TFs.

Combines the 14 unmethylated 40N TFs from B1 (`adastra_b1_15tf_v2_results.json`) with 21 additional
matched-tube C1+C4 40N human TFs from ENA PRJEB9797 (Yin et al., Science 2017) overlapping ADASTRA
BillCipher diploid (mean_BAD <= 1.05, FDR < 0.05) ChIP-seq ASB SNVs, using the exact same pure in vitro
`motifscan` + fixed `TFin3D` ProBound (`refine_selex_energy_fastread`) + sparse `.admc2` pipeline.
"""
from __future__ import annotations

import argparse
import csv
import json
import sys
from pathlib import Path

import numpy as np
from scipy.stats import binomtest, wilcoxon

HERE = Path(__file__).resolve().parent
if str(HERE) not in sys.path:
    sys.path.insert(0, str(HERE))

from adastra_b1_expanded import ZERO_40N, _summarize_group, run_one  # noqa: E402

FAMILIES = {
    'NR3C1': 'NR', 'RARA': 'NR', 'MEF2B': 'MADS', 'NR2F1': 'NR', 'ATF2': 'bZIP',
    'FLI1': 'ETS', 'FOXA2': 'Forkhead', 'ESR1': 'NR', 'SNAI2': 'C2H2', 'IRF4': 'IRF',
    'NFIC': 'CTF/NFI', 'OLIG2': 'bHLH', 'CDX2': 'Homeodomain', 'NR2C1': 'NR',
    'SP1': 'C2H2', 'JUND': 'bZIP', 'SCRT2': 'C2H2', 'GATA3': 'GATA', 'OTX2': 'Homeodomain',
    'FOXP1': 'Forkhead', 'GATA2': 'GATA',
}


def _save(out_dir: Path, state: dict) -> None:
    out_dir.mkdir(parents=True, exist_ok=True)
    (out_dir / 'adastra_scale_35tf_results.json').write_text(json.dumps(state, indent=2))
    rows = [r for e in state['per_run'] for r in e['rows']] + state.get('group_summaries', [])
    if rows:
        fnames: list[str] = []
        for r in rows:
            for k in r.keys():
                if k not in fnames:
                    fnames.append(k)
        with (out_dir / 'adastra_scale_35tf_results.tsv').open('w', newline='') as f:
            w = csv.DictWriter(f, fieldnames=fnames, delimiter='\t')
            w.writeheader()
            w.writerows(rows)


def main() -> None:
    p = argparse.ArgumentParser(description='35-TF 40N HT-SELEX -> ADASTRA ASB VEP scale-up')
    p.add_argument('--b1-v2-json', type=Path, default=HERE / 'adastra_b1_15tf_v2_results.json')
    p.add_argument('--extra-meta', type=Path, default=Path('/tmp/ena_htselex/40n_scale/extra_21_tfs.json'))
    p.add_argument('--fastq-dir', type=Path, default=Path('/tmp/ena_htselex/40n_scale'))
    p.add_argument('--adastra-zip', type=Path, default=Path('/home/antigravity/steric_run/adastra/adastra.cltf.bill_cipher.zip'))
    p.add_argument('--seq-cache', type=Path, default=Path('/home/antigravity/steric_run/adastra/hg38_flanks_51bp.json'))
    p.add_argument('--out-dir', type=Path, default=Path('/home/antigravity/steric_run/results/adastra_35tf'))
    p.add_argument('--max-snvs', type=int, default=400)
    p.add_argument('--max-reads', type=int, default=10000)
    p.add_argument('--batch-size', type=int, default=7)
    args = p.parse_args()

    out_json = args.out_dir / 'adastra_scale_35tf_results.json'
    if out_json.exists():
        state = json.loads(out_json.read_text())
    else:
        b1 = json.loads(args.b1_v2_json.read_text())
        seed_runs = [e for e in b1['per_run'] if (not e.get('methylated')) and e.get('read_len_tag') == '40N']
        state = dict(per_run=seed_runs, group_summaries=[], paired_tests={})

    done = {e['tag'] for e in state['per_run']}
    extra = json.loads(args.extra_meta.read_text())

    n_ran = 0
    for item in extra:
        tf = item['tf']
        tag = f'{tf}_40n'
        if tag in done:
            print(f'Skipping {tag} (cached)', flush=True)
            continue
        if args.batch_size > 0 and n_ran >= args.batch_size:
            break
        d = item['unmeth']
        c1 = args.fastq_dir / f'{tf}_40n_c1_{d["c1_acc"]}.fastq.gz'
        c4 = args.fastq_dir / f'{tf}_40n_c4_{d["c4_acc"]}.fastq.gz'
        if not (c1.exists() and c4.exists()):
            print(f'Skipping {tag}: missing FASTQ', flush=True)
            continue
        spec = dict(
            tag=tag,
            tf=tf,
            adastra_tf=item['adastra_tf'],
            family=FAMILIES.get(tf, 'Other'),
            read_len_tag='40N',
            methylated=False,
            cpg_family_prior=False,
            c1=str(c1),
            c4=str(c4),
            bg=str(ZERO_40N),
        )
        try:
            entry = run_one(spec, args.adastra_zip, args.seq_cache, max_snvs=args.max_snvs, max_reads=args.max_reads)
            state['per_run'].append(entry)
            done.add(tag)
            n_ran += 1
            _save(args.out_dir, state)
        except Exception as exc:
            print(f'ERROR on {tag}: {exc}', flush=True)

    # Summarize all completed unmethylated 40N TFs + paired significance tests
    all_runs = state['per_run']
    cpg_runs = [e for e in all_runs if e.get('has_cpg_consensus')]
    non_cpg_runs = [e for e in all_runs if not e.get('has_cpg_consensus')]
    gs = []
    for label, subset in (
        ('MACRO_ALL_40N', all_runs),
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
                    f"t25: c={r['conc_top25']} a={r['auroc_top25']} r={r['spearman_top25']} | "
                    f"dir: c={r['conc_direct']} a={r['auroc_direct']} r={r['spearman_direct']}",
                    flush=True,
                )

    # Paired tests across TFs
    def _paired(m_a: str, m_b: str, active_only: bool = False):
        diffs = []
        for e in all_runs:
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

    state['group_summaries'] = gs
    state['paired_tests'] = dict(
        pb_sparse_vs_pb_mono_active=_paired('probound_admc2_sparse_Zsnv', 'probound_mono_Zsnv', active_only=True),
        pb_sparse_vs_pb_mono_all=_paired('probound_admc2_sparse_Zsnv', 'probound_mono_Zsnv', active_only=False),
        pb_sparse_vs_ms_mono_all=_paired('probound_admc2_sparse_Zsnv', 'motifscan_mono_Zsnv', active_only=False),
        pb_dense_vs_ms_mono_all=_paired('probound_dense_adm_Zsnv', 'motifscan_mono_Zsnv', active_only=False),
        pb_sparse_vs_pb_dense_active=_paired('probound_admc2_sparse_Zsnv', 'probound_dense_adm_Zsnv', active_only=True),
    )
    print('\n=== PAIRED SIGNIFICANCE TESTS ===', flush=True)
    for k, v in state['paired_tests'].items():
        print(f'  {k:32s}: {v}', flush=True)
    _save(args.out_dir, state)


if __name__ == '__main__':
    main()
