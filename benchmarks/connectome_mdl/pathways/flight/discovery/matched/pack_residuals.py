"""Keep the raw correction export in two smaller, standalone tables."""
import sys,gzip
from pathlib import Path
out=Path(sys.argv[1])
src=out/'branch_corrections.csv.gz'
header,*rows=gzip.decompress(src.read_bytes()).splitlines(keepends=True)
assert len(rows)==28800
for j in [0,1]:
    dst=out/f'branch_part{j+1}.csv.gz'
    dst.write_bytes(gzip.compress(header+b''.join(rows[j*14400:(j+1)*14400]),mtime=0))
joined=[gzip.decompress((out/f'branch_part{j}.csv.gz').read_bytes()).splitlines(keepends=True)[1:] for j in (1,2)]
assert joined[0]+joined[1]==rows
