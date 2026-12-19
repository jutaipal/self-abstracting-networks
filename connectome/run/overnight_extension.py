"""Run from connectome/run on Linux. Reissue the same command to resume."""
import signal,argparse,hashlib,json,os,subprocess,sys,time,zipfile
from pathlib import Path

def main():
    p=argparse.ArgumentParser()
    p.add_argument('--workers',type=int,default=12)
    p.add_argument('--hours',type=float,default=8)
    p.add_argument('--out',default='night_extensions')
    p.add_argument('--grow-shoulders',action='store_true')
    args=p.parse_args()
    if not 0<args.hours or args.workers<1:p.error('invalid hours or workers')
    deadline=time.monotonic()+3600*args.hours
    out=Path(args.out)
    out.mkdir(parents=True,exist_ok=True)
    # Each job spends at most five parent tests. Depth is a search cap.
    jobs=[('worm','early',602,8,None),('worm','higher',4095,8,None),
          ('worm','whole',4095,6,None)]
    jobs.extend(('worm','higher',602,6,i) for i in range(8101,8107))
    jobs.extend([('fly','whole',4095,6,None),('worm','higher',602,6,None),
                 ('worm','whole',4095,8,None),('worm','higher',602,8,None)])
    files=['local_extension.py','overnight_extension.py','overnight_counts.py','extension_fast.c',
           'extension_fast.py','frozen_extension.py','source.py','../data/worm.npz','../data/fly.npz']
    files+=['models/worm%d.npz'%i for i in range(8101,8107)]
    identity={f:hashlib.sha256(Path(f).read_bytes()).hexdigest() for f in files}
    identity.update(shoulders=args.grow_shoulders,numpy=__import__('numpy').__version__)
    manifest=out/'manifest.json'
    if manifest.exists() and json.loads(manifest.read_text())!=identity:
        p.error('code, inputs or settings changed. Choose a new --out directory')
    manifest.write_text(json.dumps(identity,indent=2))
    try:
        for i,(animal,stage,motif,depth,model) in enumerate(jobs,1):
            name=f'{animal}_{stage}_{motif}_{depth}_{model or "natural"}'
            done=out/(name+'.json')
            if done.exists():continue
            remaining=deadline-time.monotonic()
            if remaining<=0:break
            print(f'Job {i}/{len(jobs)} {name} ({remaining/3600:.2f} h left)',flush=True)
            partial=out/(name+'.partial')
            cmd=[sys.executable,'-u','local_extension.py','--animal',animal,'--stage',stage,
                 '--motif',str(motif),'--depth',str(depth),'--workers',str(args.workers),
                 '--stratified','--draws','999','--max-tests','5','--checkpoint',str(out/'cache'),
                 '--output',str(partial)]
            if model:cmd+=['--model',str(model)]
            if args.grow_shoulders:cmd.append('--grow-shoulders')
            try:
                proc=subprocess.Popen(cmd,start_new_session=True)
                try:
                    code=proc.wait(timeout=remaining)
                    if code:raise subprocess.CalledProcessError(code,cmd)
                except (KeyboardInterrupt,subprocess.TimeoutExpired):
                    os.killpg(proc.pid,signal.SIGTERM)
                    proc.wait()
                    raise
            except subprocess.TimeoutExpired:
                print('Time limit reached. Repeat the command to resume.',flush=True)
                break
            os.replace(partial,done)
    finally:
        with zipfile.ZipFile(out/'results.zip','w',zipfile.ZIP_DEFLATED) as z:
            for pattern in ('*.json','*.partial','cache/*/scores.tsv'):
                for f in out.glob(pattern):z.write(f,f.relative_to(out))
        print('Results',out/'results.zip',flush=True)
if __name__=='__main__':main()
