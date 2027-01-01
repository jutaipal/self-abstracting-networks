"""Linux supervisor outside both training queues. No credentials required."""
import argparse
import fcntl
import os
import shutil
import signal
import subprocess
import sys
import tempfile
import time
from pathlib import Path
from inputs import HERE, M, load, save, sha


def memory():
    lines=Path('/proc/meminfo').read_text().splitlines()
    mem={l.split(':')[0]:int(l.split()[1])*1024 for l in lines if l.startswith(('MemAvailable:','MemTotal:'))}
    avail,total=mem['MemAvailable'],mem['MemTotal']
    cg=Path('/sys/fs/cgroup')
    if (cg/'memory.max').exists():
        limit=(cg/'memory.max').read_text().strip()
        if limit.isdigit():
            total=min(total,int(limit))
            avail=min(avail,int(limit)-int((cg/'memory.current').read_text()))
    return total,avail


def layout(n):
    cores=sorted(os.sched_getaffinity(0))
    byram=max(1,int((memory()[1]-2*1024*M)//(2*512*M)))
    width=min(len(cores)//4,8,n,byram)
    if width<1:
        raise RuntimeError('Need at least four allowed logical CPUs to run both arms within half')
    return {'off':cores[:width],'on':cores[width:2*width]}


def size(p):
    n=0
    for d,_,files in os.walk(p):
        for f in files:
            try:
                n+=(Path(d)/f).stat().st_size
            except FileNotFoundError: # atomic rename between listing and stat
                continue
    return n


def health(root,tmp):
    total,avail=memory()
    s={'available_mib':avail//M,'total_mib':total//M,
       'output_free_mib':shutil.disk_usage(root).free//M,
       'tmp_free_mib':shutil.disk_usage(tmp).free//M,
       'out_mib':size(root)//M,'cache_mib':size(tmp)//M}
    for a in ('off','on'):
        s[a+'_mib']=(size(root/a)+size(tmp/a))//M
    risk=avail<max(1536*M,total//5) or min(s['output_free_mib'],s['tmp_free_mib'])<1024
    limit=max(s['off_mib'],s['on_mib'])>=256 or s['out_mib']+s['cache_mib']>=768
    return s,('quota' if limit else 'pressure' if risk else 'ok')


def stop(p):
    for sig in [signal.SIGTERM,signal.SIGKILL]:
        try:
            os.killpg(p.pid,sig)
        except ProcessLookupError:
            break
        if sig==signal.SIGTERM:
            time.sleep(.4)
    p.wait()


def supervise(root,cfg):
    tmp=Path(cfg['cache'])
    if not tmp.is_dir() or tmp.is_symlink() or tmp.stat().st_uid!=os.getuid():
        raise RuntimeError('temporary directory absent or unsafe')
    failures=0
    def stopped():
        return (root/'STOP').exists() or (cfg.get('survey') and (root.parents[1]/'STOP').exists())
    snap=lambda state,**more: save(root/'status.json',dict(state=state,time=time.time(),
                                       failures=failures,**more))
    proc=None
    def end(sig,frame):
        raise KeyboardInterrupt
    signal.signal(signal.SIGTERM,end)
    try:
        while time.time()<cfg['deadline']:
            info,why=health(root,tmp)
            if stopped() or why=='quota':
                snap('quota reached' if why=='quota' else 'stopped',resources=info)
                return 2
            if why=='pressure':
                snap('waiting for free resources',resources=info)
                time.sleep(10)
                continue
            print('Starting or resuming',cfg['cores'],info,flush=True)
            cpus=','.join(str(x) for v in cfg['cores'].values() for x in v)
            proc=subprocess.Popen(['taskset','-c',cpus,sys.executable,'-u',str(HERE/'cycle.py'),str(root)],
                                  start_new_session=True)
            while proc.poll() is None:
                info,why=health(root,tmp)
                snap('running',pid=proc.pid,resources=info)
                expired=time.time()>=cfg['deadline']
                if why!='ok' or expired or stopped():
                    print('Stopping workers','deadline' if expired else 'requested' if why=='ok' else why,info,flush=True)
                    stop(proc)
                    proc=None
                    if expired:
                        snap('time limit, checkpoints retained',resources=info)
                        return 2
                    break
                time.sleep(2)
            if proc is None or why!='ok' or stopped():
                continue
            if proc.returncode==0 and (root/'REPORT.md').is_file():
                snap('complete',resources=health(root,tmp)[0])
                return 0
            stop(proc)
            failures+=1
            snap('worker failure',code=proc.returncode,resources=info)
            if failures>3:
                return 1
            time.sleep(min(10*failures,max(0,cfg['deadline']-time.time())))
        snap('time limit, checkpoints retained')
        return 2
    except KeyboardInterrupt:
        snap('interrupted')
        return 130
    finally:
        if proc is not None and proc.poll() is None:
            stop(proc)


def main():
    p=argparse.ArgumentParser()
    p.add_argument('--root',type=Path,required=True)
    p.add_argument('--offline',action='store_true')
    p.add_argument('--cache',type=Path)
    p.add_argument('--small',action='store_true')
    device=p.add_mutually_exclusive_group()
    device.add_argument('--cpu-only',action='store_true')
    device.add_argument('--gpu',action='store_true',help='Request paced CUDA evaluation, with CPU fallback')
    p.add_argument('--hours',type=float)
    p.add_argument('--instruments',action='store_true',help='Prioritise physical traces and external benchmarks in a survey')
    p.add_argument('--survey',action='store_true',help='Process new source panels until the deadline')
    p.add_argument('--panels',type=int,default=0,help='Optional smaller survey run, 0 means no panel limit')
    p.add_argument('--per-arm',type=int,default=8)
    p.add_argument('--three-way',action='store_true')
    p.add_argument('--openai',action='store_true',help='Two optional post-freeze text requests, $1 local cap')
    a=p.parse_args()
    if a.instruments:
        a.survey=True
    if a.hours is None:
        a.hours=4 if a.survey else 8
    if not 0<a.hours<=24 or a.panels<0:
        p.error('hours must be in (0,24] and panels must be nonnegative')
    if a.survey:
        a.three_way=True
    api_key=os.environ.pop('OPENAI_API_KEY','')
    root=a.root.resolve()
    root.mkdir(exist_ok=True,mode=0o700,parents=True)
    with (root/'lock').open('a') as lock:
        fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
        return locked_run(a,root,api_key,p)


def locked_run(a,root,api_key,p):
    code={f.name:sha(f.read_bytes()) for f in list(HERE.glob('*.py'))+[HERE/'sources.json']}
    if a.survey:
        for name in ('M4.csv','NAB.txt','instruments.json'):
            code[name]=sha((HERE/name).read_bytes())
    if (root/'config.json').exists():
        cfg=load(root/'config.json')
        if bool(cfg.get('instruments'))!=a.instruments:
            raise ValueError('instrument mode differs from the saved run')
        if bool(cfg.get('survey'))!=a.survey:
            raise ValueError('survey mode differs from the saved run')
        if cfg['code']!=code:
            raise ValueError('changed code, start a new run')
        if cfg['deadline']<time.time():
            cfg['deadline']=time.time()+3600*a.hours
    else:
        tmp=Path(tempfile.mkdtemp(prefix='sift-')) if not a.cache else a.cache.resolve()
        if not 0<a.hours<=24:
            raise ValueError('expected a finite positive time limit up to 24 hours')
        cfg=dict(three_way=a.three_way,offline=a.offline,cache=str(tmp),deadline=time.time()+3600*a.hours,
            extra=5,cores=layout(a.per_arm),code=code,
            gpu=a.gpu or (not a.cpu_only and shutil.which('nvidia-smi') is not None),
            horizons=[1,6,12] if a.small else [1,2,3,4,5,6,8,10,12,16,20,24,32,40,48])
    if a.survey:
        cfg.update(survey=True,panels=a.panels,instruments=a.instruments)
    if a.openai and (not api_key.strip() or cfg['offline'] or a.offline):
        why='offline' if cfg['offline'] or a.offline else 'missing API key'
        save(root/'advice-status.json',dict(state='skipped',reason=why))
        print('Skipping optional OpenAI review due to',why,'and continuing locally',flush=True)
        a.openai=False
    if cfg['gpu']:
        print('CUDA requested for paced evaluation, CPU fallback enabled.',flush=True)
    save(root/'config.json',cfg)
    print('Data and exact residues',cfg['cache'],flush=True)
    if a.survey:
        from survey import run
        return run(root,cfg,api_key if a.openai else '')
    rc=0 if (root/'REPORT.md').exists() else supervise(root,cfg)
    if rc or not a.openai:
        return rc
    cache=Path(cfg['cache'])
    if (root/'STOP').exists() or time.time()+70>cfg['deadline'] or health(root,cache)[1]!='ok':
        print('Advisory stage skipped. Check STOP, remaining time and resources.',flush=True)
        return 2
    # No training process exists here. Nothing from advice goes into the solver.
    from advice import advise
    save(root/'advice-status.json',dict(state='reviewing'))
    advise(root,cache,api_key)
    stages={k:load(root/'advice'/(k+'.json'))['status'] for k in ('scout','review')}
    save(root/'advice-status.json',dict(state='finished',stages=stages))
    print('Advisory statuses',stages,root/'morning.zip',flush=True)
    return 0


if __name__=='__main__':
    sys.exit(main())
