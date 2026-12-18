"""Regenerate the motif dictionaries with motifscan (installed as tss_motif).

pfm_autoseed/  42 de novo motifs from tss_motif.autoseed on this dataset, with the parameters the
               clutter notebook passed to autoseed_v2.2.py (min_k 5, max_k 8, top_n 100,
               max_extension 4, count_threshold 100, length_cutoff 0.35, mismatches 1,
               similarity_cutoff 0.20). Replaces the four compiled C binaries that pipeline needs.
pfm_motifscan/ the 8 refined seeds named in the pfm-based classifier notebook, rebuilt with
               tss_motif.build_motifs (localmax-motif motif mode, 1 mismatch), for comparison.

Install: pip install git+https://github.com/jutaipal/motifscan.git@23e4fc8 (the commit this repo's
mechanism-resolved workflows pin).
"""
import sys, os, json
import numpy as np, tss_motif as m

NOTEBOOK_SEEDS = ['CGnnnACGT', 'TCACGTGAC', 'TCTCGCGAGA', 'TTTTACGACA',
                  'CCGCCATCTT', 'TAAACAC', 'CCGGAAGTG', 'ACGTnnnnnACGT']

def ic(counts):
    p = counts / np.clip(counts.sum(0), 1e-9, None)
    return float((2 + (p * np.log2(np.clip(p, 1e-9, None))).sum(0)).sum())

def main(signal, background, outroot='.'):
    d = os.path.join(outroot, 'pfm_autoseed'); os.makedirs(d, exist_ok=True)
    r = m.autoseed(signal, background, min_k=5, max_k=8, top_n=100, max_extension=4,
                   count_threshold=100, length_cutoff=0.35, mismatches=1,
                   similarity_cutoff=0.20, svg=False, verbose=False)
    meta = []
    for i, mo in enumerate(r['motifs'], 1):
        c = np.asarray(mo['counts'], dtype=float)
        np.savetxt(os.path.join(d, f'model_{i:02d}.pfm'), c, fmt='%.4f', delimiter='\t')
        meta.append(dict(i=i, name=str(mo.get('name')), width=int(c.shape[1]), ic=round(ic(c), 2)))
    json.dump(meta, open(os.path.join(d, 'meta.json'), 'w'), indent=1)
    print(f'autoseed: {len(meta)} motifs')
    d2 = os.path.join(outroot, 'pfm_motifscan'); os.makedirs(d2, exist_ok=True)
    for mo in m.build_motifs(signal, background, NOTEBOOK_SEEDS, mismatches=1)['motifs']:
        c = np.asarray(mo['counts'], dtype=float)
        np.savetxt(os.path.join(d2, f"{mo['seed']}.pfm"), c, fmt='%.4f', delimiter='\t')
    print(f'build_motifs: {len(NOTEBOOK_SEEDS)} seeds')

if __name__ == '__main__':
    main(sys.argv[1], sys.argv[2], sys.argv[3] if len(sys.argv) > 3 else '.')
