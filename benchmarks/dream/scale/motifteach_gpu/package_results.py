"""Package logs, metrics, config, fit checkpoints and teacher calibration.
No row-level predictions, original sequence data or labels are exported.
Works on incomplete (interrupted) runs as well.
"""
import argparse,zipfile
from pathlib import Path
def main():
    p=argparse.ArgumentParser();p.add_argument('--run',type=Path,required=True);a=p.parse_args()
    r=a.run.resolve()
    if not (r/'manifest.json').exists():raise FileNotFoundError(r/'manifest.json')
    out=r.with_suffix('.zip') if r.suffix=='' else Path(str(r)+'.zip')
    tmp=Path(str(out)+'.tmp')
    with zipfile.ZipFile(tmp,'w',compression=zipfile.ZIP_DEFLATED,compresslevel=5) as z:
        for f in sorted(r.rglob('*')):
            if f.is_file() and f.name!='predictions_local.npz' and not f.name.endswith('.tmp'):
                z.write(f,(Path(r.name)/f.relative_to(r)).as_posix())
    tmp.replace(out);print(f'Results: {out} ({out.stat().st_size:,} bytes)',flush=True)
if __name__=='__main__':main()
