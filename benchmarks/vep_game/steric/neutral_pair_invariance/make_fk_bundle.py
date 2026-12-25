"""Build a feature-kept bundle on synthetic 80-bp backgrounds.

The real feature_kept_dream bundle needs DREAM 2022 `demo_train.txt`, whose SHA-256 the builder
pins and which is not available offline. This script calls the project's own
`build_feature_kept` unchanged, with only the verified-sequence loader replaced, so the bundle,
the word catalogue, the redraws and the neutral-SNV verification are built by the project's code.
The backgrounds are synthetic and are labelled as such; swapping in demo_train.txt reproduces the
published task exactly.
"""
import sys
from pathlib import Path

import numpy as np

VEP = Path("/home/claude/jutaipal/san-steric/benchmarks/vep_game")
for d in (str(VEP), str(VEP / "builders"), str(VEP / "steric")):
    if d not in sys.path:
        sys.path.insert(0, d)

import build_feature_kept as bfk

N_SEQ = 3000
SEQ_LEN = 80
SEED = 4242


def synthetic_sequences(n=N_SEQ, length=SEQ_LEN, seed=SEED):
    """order-1 Markov backgrounds with yeast-like composition, no planted features"""
    rng = np.random.default_rng(seed)
    bases = np.array(list("ACGT"))
    # transition matrix with AT-rich stationary composition, mild AA/TT runs as in yeast promoters
    T = np.array([[0.36, 0.18, 0.16, 0.30],
                  [0.34, 0.20, 0.14, 0.32],
                  [0.32, 0.17, 0.19, 0.32],
                  [0.30, 0.16, 0.18, 0.36]])
    T = T / T.sum(1, keepdims=True)
    out = []
    for _ in range(n):
        idx = np.empty(length, dtype=int)
        idx[0] = rng.integers(4)
        for j in range(1, length):
            idx[j] = rng.choice(4, p=T[idx[j - 1]])
        out.append("".join(bases[idx]))
    return out


def main():
    import argparse
    ap = argparse.ArgumentParser()
    ap.add_argument("--out-dir", default="/home/claude/clutter-bench/bundles")
    ap.add_argument("--source", default=None,
                    help="real DREAM demo_train.txt; its SHA-256 is verified by the builder itself. "
                         "Omitted, synthetic backgrounds are substituted instead.")
    ap.add_argument("--name", default=None)
    args = ap.parse_args()
    out_dir = Path(args.out_dir)
    use_real = args.source is not None
    name = args.name or ("fk_dream" if use_real else "fk_synth")
    seqs = None if use_real else synthetic_sequences()
    if use_real:
        print("real source: %s" % args.source)
    else:
        print("synthetic backgrounds: %d x %d bp, GC %.3f"
              % (len(seqs), len(seqs[0]), np.mean([(s.count("G") + s.count("C")) / len(s) for s in seqs])))

    original_loader = bfk.load_verified_sequences
    original_scan = bfk._scan_sites
    captured = {}

    def capture_scan(seq, mapping, words):
        # the builder keeps the word catalogue internal; record it so the benchmark can verify
        # neutral pairs against the same 48 words
        if "words" not in captured:
            captured["words"] = list(words)
            captured["mapping"] = dict(mapping)
        return original_scan(seq, mapping, words)

    if not use_real:
        bfk.load_verified_sequences = lambda path, tag: list(seqs)
    bfk._scan_sites = capture_scan
    try:
        source = Path(args.source) if use_real else Path("synthetic_backgrounds")
        dest = bfk.build_feature_kept(source, "dream", out_dir / name)
    finally:
        bfk.load_verified_sequences = original_loader
        bfk._scan_sites = original_scan
    import json
    words = captured["words"]
    (Path(dest) / "words.json").write_text(json.dumps(words))
    print("captured catalogue: %d words (%d 5-mers, %d 7-mers)"
          % (len(words), sum(len(w) == 5 for w in words), sum(len(w) == 7 for w in words)))
    print("built bundle in %s" % dest)
    for p in sorted(Path(dest).iterdir()):
        print("   %-28s %8d bytes" % (p.name, p.stat().st_size))


if __name__ == "__main__":
    main()
