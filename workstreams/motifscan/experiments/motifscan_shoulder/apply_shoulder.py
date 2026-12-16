"""Apply optional shoulder hook to the pinned motifscan source."""
from pathlib import Path
import argparse,shutil
def apply(root):
    root=Path(root);p=root/'tss_motif'/'autoseed.py';s=p.read_text()
    if 'shoulder_confirmation=None, shoulder_opts=None' not in s:
        def replace(old,new):
            nonlocal s
            if s.count(old)!=1:raise ValueError('Unexpected source: '+old[:100])
            s=s.replace(old,new,1)
        replace('match_width=True, match_columns=True, column_normalise=True):\n    """De novo motifs',
                'match_width=True, match_columns=True, column_normalise=True,\n             shoulder_confirmation=None, shoulder_opts=None):\n    """De novo motifs')
        replace('    length_rule how k-mers of different length are compared when seeds are found (see find_seeds):',
                '''    shoulder_confirmation: independent (signal, background) sequence files for experimental shoulder
       proposals. Additional supported non-peak seeds enter the same shard/PWM/ADM pipeline.
       shoulder_opts configures tests; shoulder_evidence records the original-data support.
       A significant conditional contrast is not proof of a distinct binding mode.
    length_rule how k-mers of different length are compared when seeds are found (see find_seeds):''')
        replace('''    _fs = lambda rule: find_seeds(signal, background, min_k, max_k, count_threshold, length_cutoff,
                                  non_acgt=nacgt, length_rule=rule, z=z, sort=None, threads=nth,
                                  _legacy_scale=legacy, **reg)''','''    if shoulder_confirmation is not None:
        if legacy or background is None or any(reg[k] is not None for k in
                ("signal_regions", "background_regions", "exclude", "background_exclude", "summit")) or pad:
            raise ValueError("shoulders currently require unmasked signal/background sequence files, nonlegacy mode")
        if isinstance(shoulder_confirmation, (str, bytes)) or len(shoulder_confirmation) != 2:
            raise ValueError("shoulder_confirmation must be an independent (signal, background) pair")
        if any(p is None for p in shoulder_confirmation):
            raise ValueError("both independent confirmation files are required")
    _fs = lambda rule: find_seeds(signal, background, min_k, max_k, count_threshold, length_cutoff,
                                  non_acgt=nacgt, length_rule=rule, z=z, sort=None, threads=nth,
                                  all_kmers=shoulder_confirmation is not None, _legacy_scale=legacy, **reg)''')
        replace('''    order = sorted(range(len(s["kmer"])), key=lambda i: s["kmer"][i].encode(), reverse=True)
    if seed_sort == "signal":''','''    candidates = range(len(s["kmer"])) if shoulder_confirmation is None else np.flatnonzero(s["localmax"])
    order = sorted(candidates, key=lambda i: s["kmer"][i].encode(), reverse=True)
    if seed_sort == "signal":''')
        replace('''    seeds = {k: ([v[i] for i in order] if isinstance(v, list) else np.asarray(v)[order]) for k, v in s.items()}
    log("Found %d initial seeds" % len(order))''','''    shoulder_evidence = []
    if shoulder_confirmation is not None and order:
        from .generate import read_sequences
        from .shoulder import propose_shoulders
        extra, shoulder_evidence = propose_shoulders(
            s, order, (read_sequences(signal), read_sequences(background)),
            tuple(read_sequences(p) for p in shoulder_confirmation), non_acgt=nacgt, **dict(shoulder_opts or {}))
        order = list(order) + extra
        log("Added %d independently confirmed shoulder proposals" % len(extra))
    seeds = {k: ([v[i] for i in order] if isinstance(v, list) else np.asarray(v)[order]) for k, v in s.items()}
    log("Found %d initial seeds" % len(order))''')
        replace('''    if mode == "both":                                   # ADDED: the same sequences, scanned for known motifs
        out["known"]''','''    if shoulder_confirmation is not None:
        out["shoulder_evidence"] = shoulder_evidence
        summary["shoulder_seeds"] = len(shoulder_evidence)
    if mode == "both":                                   # ADDED: the same sequences, scanned for known motifs
        out["known"]''')
        compile(s,str(p),'exec');p.write_text(s)
    shutil.copyfile(Path(__file__).with_name('shoulder.py'),root/'tss_motif'/'shoulder.py')
if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('checkout');apply(p.parse_args().checkout)
