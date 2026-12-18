"""Use hashFrag filtering modules with exhaustive SW scores for a small audit.
Install upstream hashFrag, or add its pinned source directory to PYTHONPATH.
For large splits use full_hashfrag.sh instead. No BLAST candidate stage here.
"""
from pathlib import Path
from types import SimpleNamespace
import json, gzip, sys
from Bio import SeqIO, Align
from hashFrag.modules import filter_candidates_module, filter_test_split_module

p=Path(sys.argv[1] if len(sys.argv)>1 else 'audit').resolve()
train=list(SeqIO.parse(p/'train.fa','fasta')); query=list(SeqIO.parse(p/'query.fa','fasta'))
align=Align.PairwiseAligner(mode='local',match_score=1,mismatch_score=-1,open_gap_score=-2,extend_gap_score=-1)
scores=p/'all_pair_sw.tsv'
maxima={}
with scores.open('w') as f:
    for q in query:
        best=0
        for t in train:
            s=max(align.score(q.seq,t.seq),align.score(q.seq,t.seq.reverse_complement()))
            f.write(f'{q.id}\t{t.id}\t{s}\n'); best=max(best,s)
        maxima[q.id]=best
filter_candidates_module.run(SimpleNamespace(input_path=str(scores),threshold=60,output_dir=str(p)))
filter_test_split_module.run(SimpleNamespace(train_fasta_path=str(p/'train.fa'),test_fasta_path=str(p/'query.fa'),hits_path=str(p/'hashFrag.similar_pairs.tsv')))
with gzip.open(p/'query.filtered.fa','rt') as f: keep={q.id for q in SeqIO.parse(f,'fasta')}
near={q.id for q in query if int(q.id.split('_')[-1])>=100}; novel={q.id for q in query}-near
res=dict(train=len(train),queries=len(query),threshold=60,near_removed=len(near-keep),near_kept=len(near&keep),novel_removed=len(novel-keep),novel_kept=len(novel&keep),novel_max=max(maxima[q] for q in novel),near_min=min(maxima[q] for q in near),maxima=maxima)
(p/'audit_summary.json').write_text(json.dumps(res,indent=2)+'\n')
print({k:v for k,v in res.items() if k!='maxima'})
