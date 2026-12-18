"""Check against the upstream evaluation.py checkout with the same parquet labels."""
import contextlib,io,sys,re
from pathlib import Path
import numpy as np
import pandas as pd
import pyarrow.parquet as pq
sys.path.insert(0,str(Path.cwd()))
import evaluation
test=pq.read_table('data/test-00000-of-00001.parquet').to_pandas()
assert np.array_equal(test.row_id.to_numpy(),np.arange(len(test)))
assert np.array_equal(test.activity.to_numpy(),np.load('scaled.npz')['yt'])
# Only replace the official label reader to use the verified parquet equivalent.
evaluation.load_ground_truth=lambda _:test.activity.to_numpy().astype(float)
pred=sum(np.load(f+'.npy') for f in ['pos','residual','position_slope'])[340000:411103]
stream=io.StringIO()
with contextlib.redirect_stdout(stream):
    evaluation.evaluate_predictions(pred)
print(stream.getvalue())
row=pd.read_csv('results.tsv',sep='\t').set_index('name').loc['pos_residual_slope']
for key in ['Pearson','Spearman']:
    v=float(re.search(key+r' Score: ([0-9.]+)',stream.getvalue())[1])
    assert abs(v-row[key.lower()+'_score'])<1e-10
