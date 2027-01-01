"""Convert assigned states to opaque codes and hide all test chords jointly."""
import csv
from hashlib import sha256
from pathlib import Path
from collections import defaultdict, deque
import sys

def code(*args):
    return sha256('|'.join(args).encode('utf8')).hexdigest()[:16]


def read(data):
    with (data/'observations.tsv').open() as f:
        rows=list(csv.DictReader(f,delimiter='\t'))
    assert len(rows)==151 and len(set(r['air_nm'] for r in rows))==151
    assert not ({r['reference'] for r in rows if r['ion']=='HgI'} &
                {r['reference'] for r in rows if r['ion']=='HgII'})
    assert all(400 <= float(r['air_nm']) <= 700 and float(r['sigma_nm'])>0 for r in rows)
    return rows


def package(rows,ion,seed='main'):
    result=[]
    for r in rows:
        if r['ion']!=ion:
            continue
        a,b=[code(ion,r[x]) for x in ('lower','upper')]
        result.append((a,b,float(r['air_nm']),float(r['sigma_nm'])))
    assert len({(a,b) for a,b,*_ in result})==len(result)
    return sorted(result,key=lambda r: code(seed,r[0],r[1]))


def path(graph,start,stop):
    todo=deque([(start,[])])
    seen={start}
    while todo:
        node,terms=todo.popleft()
        if node==stop:
            return terms
        for nxt,index in graph[node]:
            if nxt not in seen:
                seen.add(nxt)
                todo.append((nxt,terms+[index]))
    return None


def add(graph,a,b,k):
    graph[a].append((b,k))
    graph[b].append((a,-k))


def split(edges):
    graph=defaultdict(list)
    keep,hide=[],[]
    for row in edges:
        a,b=row[:2]
        if path(graph,a,b) is None:
            keep.append(row)
            add(graph,a,b,len(keep))
        else:
            hide.append(row)
    return keep,hide


def dump(out,filename,rows):
    with (out/filename).open('w') as f:
        csv.writer(f,lineterminator='\n').writerows(rows)


def prepare(data,out):
    out.mkdir(parents=True,exist_ok=True)
    rows=read(data)
    train=package(rows,'HgI')
    test=package(rows,'HgII')
    assert not ({x for a,b,*_ in train for x in (a,b)} & {x for a,b,*_ in test for x in (a,b)})
    dump(out,'learn.csv',[v[:3] for v in train])
    keep,hide=split(test)
    dump(out,'measured.csv',[v[:3] for v in keep])
    dump(out,'missing.csv',[v[:2] for v in hide])
    for x in (train,test):
        print(len(x),len(set(z for a,b,*_ in x for z in (a,b))),list(map(len,split(x))))


if __name__=='__main__':
    prepare(*map(Path,sys.argv[1:]))
