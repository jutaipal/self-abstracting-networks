"""Replay H-ASA on the frozen audition. Export only synthesizer outputs."""
from collections import Counter
from dataclasses import asdict
from hashlib import sha256
from pathlib import Path
import json
import struct
import sys
import numpy as np
from scipy.io import wavfile

from san.hasa import backtrack_perceptual
from .bank import HERE
from .codec import RATE, RANKS, pcm, ladder, restore, decode


def data(name):
    return json.loads((HERE/(name+'.json')).read_text())


def grade(vote, query):
    rating,*tokens = vote.split()
    if len(tokens)!=len(query) or rating not in ('H','B','S'):
        raise ValueError(vote)
    n = sum(v[:-1]==c for v,c in zip(tokens,query))
    return dict(heard=tokens, quality=rating, correct=n, passed=rating=='H' and n>=5)


def export(path,items):
    audio = []
    index = []
    for label,raw in items:
        index.append([round(sum(map(len,audio))/RATE,4),label])
        audio.extend([np.frombuffer(raw, '<i2'),np.zeros(round(.52*RATE),dtype='<i2')])
    wavfile.write(path,RATE,np.concatenate(audio[:-1]))
    notice = b"Milk by Xepheris. Research VCV synthesis. New phonetic strings, phase-aligned joins and optional low-rank resynthesis. No source bank edits.\0"
    meta = b'INFOICMT'+struct.pack('<I',len(notice))+notice+b'\0'*(len(notice)%2)
    buf = path.read_bytes()+b'LIST'+struct.pack('<I',len(meta))+meta
    path.write_bytes(buf[:4]+struct.pack('<I',len(buf)-8)+buf[8:])
    return dict(file=path.name,sha256=sha256(path.read_bytes()).hexdigest(),index=index)


def run(folder,out):
    out.mkdir(exist_ok=True,parents=True)
    rows = data('paths')
    grades, handles = {}, {}
    for key,v in zip(data('key'),data('votes')['votes'],strict=True):
        for i,mode,lvl in key['entries']:
            query = rows[i][mode]['consonants'] if mode=='control' else rows[i]['request']
            gid = (i,mode,lvl)
            grades[gid] = grade(v,query)
            handles[gid] = key['sha']
    tracks = {}
    decisions = []
    demos = []
    for i,row in enumerate(rows):
        for mode in ('learned','fixed','random','control'):
            full = pcm(np.load(folder/f'{i}-{mode}.npy'))
            def verify(lvl,raw):
                if sha256(raw).hexdigest()!=handles[i,mode,lvl]:
                    raise ValueError('different rendition from rated clip')
                tracks[i,mode,lvl] = raw
            verify('full',full)
            if mode in ('random','control'):
                continue
            packets = tuple(ladder(full))
            by_payload = {p.payload:p.level for p in packets}
            for p in packets:
                verify(p.level,decode(p.payload))
                if restore(p.payload,p.detail)!=full:
                    raise ValueError("inexact residual")
            trace = []
            selected = None
            if grades[i,mode,'full']['passed']:
                result = backtrack_perceptual(
                    full,packets,restore=restore,
                    listen=lambda b: grades[i,mode,by_payload[b]]['passed'],
                    invariants={'duration':lambda b:len(decode(b))==len(full)})
                selected = result.selected.level if result.selected else 'full'
                trace = [asdict(t) for t in result.trace]
            decisions.append(dict(request=i,mode=mode,selected=selected,trace=trace,pcm=len(full)))
            if mode=='learned' and selected:
                demos.append((str(i)+' '+selected,tracks[i,mode,selected]))
    summary = {}
    for mode in ('learned','fixed','random','control'):
        for lvl in (['full',*map(str,RANKS)] if mode in ('learned','fixed') else ['full']):
            panel = [grades[i,mode,lvl] for i in range(len(rows))]
            summary[mode+'_'+lvl] = dict(correct=sum(g['correct'] for g in panel),
                  exact=sum(g['correct']==7 for g in panel), passed=sum(g['passed'] for g in panel),
                  quality=dict(Counter(g['quality'] for g in panel)))
    # Pair the two approaches on supplementary cases chosen for different paths.
    trials,extra = data('more'),[]
    for k,v in zip(data('extra-key'),data('extra-votes')['votes'],strict=True):
        extra.append(dict(**k,**grade(v,trials[k['id']]['request'])))
    paths = {}
    for m in ('random','global','ordered','learned','fixed'):
        paths[m] = dict(joins=sum(t[m]['context'] for t in trials),
                        consonants=sum(t[m]['tokens'] for t in trials),
                        exact=sum(t[m]['context']==6 and t[m]['tokens']==7 for t in trials))
    comparison = [('random',tracks[0,'random','full'])]
    comparison += [('rank '+str(k),tracks[0,'learned',str(k)]) for k in reversed(RANKS)]
    comparison += [('full',tracks[0,'learned','full'])]
    files = [export(out/'Milk-syllables.wav',demos),
             export(out/'Milk-backtracking.wav',comparison)]
    return dict(decisions=decisions, summary=summary, paths=paths, extra=extra, files=files,
                grades=[dict(id=i,mode=m,level=k,**v) for (i,m,k),v in grades.items()])


if __name__=='__main__':
    print(json.dumps(run(*map(Path,sys.argv[1:])), indent=2, allow_nan=False))
