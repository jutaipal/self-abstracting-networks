"""Construct one panel at a time. Ground truth stays outside the diagnostic."""
from itertools import combinations
from pathlib import Path
import sys
from prepare import code, dump, read

SEED = '20270103'
IONS = ('HgI', 'HgII')


def catalogue(folder, ion):
    return [(r['lower'], r['upper'], float(r['air_nm']), float(r['sigma_nm']))
            for r in read(folder) if r['ion'] == ion]


def masks(rows):
    names = sorted({v for a, b, *_ in rows for v in (a, b)})
    assert len(set(frozenset((a,b)) for a,b,*_ in rows)) == len(rows)
    return [(a,b) for a,b in combinations(names, 2)
            if a.rsplit(' ',1)[0] == b.rsplit(' ',1)[0]]


def panel(ion, rows, pair):
    tag = code(SEED, ion, *pair)
    first, second = pair
    names = {v:code(tag, v) for a,b,*_ in rows for v in (a,b)}
    assert len(set(names.values())) == len(names)
    names[second] = names[first]
    ordered = sorted(rows, key=lambda r:code(tag, 'order', r[0], r[1]))
    data = [(names[a],names[b],y,s) for a,b,y,s in ordered]
    moved = [int(b==second)-int(a==second) for a,b,*_ in ordered]
    return tag, data, names[first], moved


def generate(src, folder):
    folder.mkdir(parents=True, exist_ok=True)
    count = 0
    for ion in IONS:
        rows = catalogue(src, ion)
        for pair in masks(rows):
            tag, data, _, _ = panel(ion, rows, pair)
            dump(folder, tag+'.csv', data)
            count += 1
    assert count == len(list(folder.glob('*.csv'))) == 70


if __name__ == '__main__':
    generate(*map(Path,sys.argv[1:]))
