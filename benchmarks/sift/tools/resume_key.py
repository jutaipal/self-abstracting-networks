"""Attach the optional post-run reviewer to a local instrument run via a clean restart.

Run from the checkout root. This helper may be fetched separately. Do not
replace a running survey's Python files or edit its configuration.
"""
import fcntl
import getpass
import hashlib
import json
import os
from pathlib import Path
import subprocess
import sys
import tempfile
import time
import warnings


def busy(root):
    with (root/'lock').open('r') as f:
        try:
            fcntl.flock(f,fcntl.LOCK_EX | fcntl.LOCK_NB)
        except BlockingIOError:
            return True
        return False


def choose(home):
    active=[p.parent for p in home.glob('*/lock') if busy(p.parent)]
    if len(active)!=1:
        raise SystemExit(f'Found {len(active)} active SIFT runs. No change. Specify one run directory.')
    return active[0]


def load(path):
    return json.loads(path.read_bytes())


def check(root,here):
    cfg=load(root/'config.json')
    if not cfg.get('instruments') or cfg['offline'] or not Path(cfg['cache']).is_dir():
        raise SystemExit('Need an online instrument survey and its existing scratch directory.')
    if load(root/'advice-status.json').get('reason')!='missing API key':
        raise SystemExit('This helper only restarts runs that skipped the key prompt.')
    files=list(here.glob('*.py'))+[here/n for n in ('sources.json','M4.csv','NAB.txt','instruments.json')]
    if {f.name:hashlib.sha256(f.read_bytes()).hexdigest() for f in files}!=cfg['code']:
        raise SystemExit('Restore the original checkout before resuming. No change.')
    if cfg['deadline']<=time.time()+90:
        raise SystemExit('Too little time for review before the original deadline. No change.')
    return cfg


def resume(root,here):
    check(root,here)
    print('Run',root,flush=True)
    with warnings.catch_warnings():
        warnings.simplefilter('error',getpass.GetPassWarning)
        key=getpass.getpass('OpenAI API key (hidden, no timeout, Enter cancels): ').strip()
    if not key:
        print('Cancelled. No change.')
        return
    cfg=check(root,here)
    stop=root/'STOP'
    end=time.monotonic()+180
    while busy(root) and not stop.exists():
        state=load(root/'status.json')['state']
        if state in ('running','pacing for storage and remaining sources','waiting for resources'):
            check(root,here)
            print('Requesting a checkpoint stop...',flush=True)
            stop.touch()
            break
        if time.monotonic()>=end:
            raise SystemExit('Still acquiring data. No stop requested. Try later.')
        time.sleep(.5)
    if not stop.exists():
        raise SystemExit('Run already ended. No restart requested.')
    end=time.monotonic()+120
    while busy(root):
        if time.monotonic()>=end:
            raise SystemExit('Still closing. STOP retained. Retry with this run directory.')
        time.sleep(.25)
    check(root,here)
    # Pre-fix checkouts reuse this derived file even when it records a cutoff.
    # Archive it outside the packet. Never change a sealed fit or input.
    backup=Path(tempfile.mkdtemp(prefix='pause-',dir=root))
    m4=root/'instruments'/'m4.json'
    if m4.exists():
        m4.rename(backup/m4.name)
    stop.rename(backup/'STOP')
    args=['bash',str(here/'start.sh'),'--instruments','--openai','--panels',str(cfg['panels']),
          '--gpu' if cfg['gpu'] else '--cpu-only']
    subprocess.run(args,env=dict(os.environ,SIFT_RUN=str(root),OPENAI_API_KEY=key),
                   stdin=subprocess.DEVNULL,check=True)
    for _ in range(100):
        if busy(root):
            print('Supervisor lock acquired. Original deadline retained. API review runs at the end.')
            return
        time.sleep(.1)
    raise SystemExit(f'Could not confirm restart. Check {root}/log before retrying.')


if __name__=='__main__':
    if len(sys.argv)>2:
        raise SystemExit('Usage: resume_key.py [run-directory]')
    root=Path(sys.argv[1]) if len(sys.argv)==2 else choose(Path.home()/'sift-runs')
    resume(root.resolve(),Path.cwd()/'benchmarks'/'sift')
