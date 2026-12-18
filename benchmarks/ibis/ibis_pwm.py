#!/usr/bin/env python3
"""Train-only motifscan adapter for the IBIS basic PWM submission track.
Input: FASTA, FASTQ, or one DNA sequence per line (including .gz).
No test sequences or external motif databases are used to choose the matrices.
"""
import argparse, gzip, json, re, tempfile, time
from pathlib import Path
import numpy as np
import tss_motif as tm


def sequences(path):
    op = gzip.open if str(path).endswith('.gz') else open
    with op(path, 'rt') as f:
        first = f.readline()
        if not first: raise ValueError(f'Empty input: {path}')
        if first.startswith('>'):
            parts = []
            for line in f:
                if line.startswith('>'):
                    if parts: yield ''.join(parts).upper()
                    parts = []
                else: parts.append(line.strip())
            if parts: yield ''.join(parts).upper()
        elif first.startswith('@'):
            while first:
                seq, plus, qual = f.readline().strip(), f.readline(), f.readline().strip()
                if not first.startswith('@') or not plus.startswith('+') or len(seq) != len(qual):
                    raise ValueError('Expected four-line FASTQ records')
                yield seq.upper()
                first = f.readline()
        else:
            import itertools
            for line in itertools.chain([first], f):
                if line.strip(): yield line.strip().upper()


def to_fasta(src, dst):
    n = 0
    with open(dst, 'w') as f:
        for s in sequences(src):
            if not s or not re.fullmatch('[ACGTN]+',s):
                raise ValueError(f'Non-DNA sequence in {src}: {s[:50]}')
            n += 1
            f.write(f'>r{n}\n{s}\n')
    if not n: raise ValueError(f'No sequences: {src}')
    return n


def pfm(counts):
    """motifscan counts: A,C,G,T rows; IBIS: one position per row."""
    a = np.asarray(counts, dtype=float)
    if a.ndim != 2 or a.shape[0] != 4 or not 5 <= a.shape[1] <= 30:
        raise ValueError(f'Unsupported matrix shape {a.shape}')
    if not np.all(np.isfinite(a)) or np.any(a<0) or np.any(a.sum(axis=0)<=0):
        raise ValueError('Invalid/empty PFM columns')
    return (a / a.sum(axis=0)).T


def train(tf, signal, background, outfile, threads=4, top_n=100, fast=False):
    if not re.fullmatch('[A-Za-z0-9_]+', tf): raise ValueError('Invalid TF name')
    start = time.monotonic()
    with tempfile.TemporaryDirectory() as tmp:
        sig, bg = Path(tmp)/'sig.fa', Path(tmp)/'bg.fa'
        ns, nb = to_fasta(signal, sig), to_fasta(background, bg)
        # Original discovery settings except output-only annotations and ADM track.
        # IBIS PWM track does not use ADMs; never select motifs by known TF identity.
        r = tm.autoseed(str(sig), str(bg), top_n=top_n, threads=threads,
                        best_match=False, known=False, adm=False, svg=False, fast=fast)
    models=[]
    for m in r['motifs']:
        try: p=pfm(m['counts'])
        except ValueError: continue
        models.append((m, p))
        if len(models)==4: break
    if not models: raise RuntimeError(f'No valid motif detected for {tf}')
    with open(outfile, 'w') as f:
        for i,(m,p) in enumerate(models, 1):
            tag=f'motifscan_{i}'
            if len(tf)<=16: tag=f'{tf}_{tag}'
            f.write(f'>{tf} {tag}\n')
            for row in p: f.write(' '.join(f'{x:.5f}' for x in row)+'\n')
            f.write('\n')
    meta=dict(tf=tf,n_signal=ns,n_background=nb,seconds=time.monotonic()-start,
              threads=threads,top_n=top_n,fast=fast,models=[dict(seed=m['refined_seed'],width=len(p)) for m,p in models])
    Path(str(outfile)+'.json').write_text(json.dumps(meta,indent=2)+'\n')
    return meta


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--tf',required=True);p.add_argument('--signal',required=True);p.add_argument('--background',required=True)
    p.add_argument('--out',required=True);p.add_argument('--threads',type=int,default=4);p.add_argument('--top-n',type=int,default=100)
    p.add_argument('--fast',action='store_true',help='Skip replicate stability checks; smoke tests only')
    a=p.parse_args();print(json.dumps(train(a.tf,a.signal,a.background,a.out,a.threads,a.top_n,a.fast),indent=2))
if __name__=='__main__':main()
