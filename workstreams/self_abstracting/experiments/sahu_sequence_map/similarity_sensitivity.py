"""R017 follow-up. Hold all prediction weights fixed while removing near neighbours."""
from residual_design import m, near, np, OLD, sr


def main():
    parser = m.argparse.ArgumentParser(description=__doc__)
    parser.add_argument('input',type=m.pathlib.Path)
    parser.add_argument('--cache',type=m.pathlib.Path,default=m.HERE/'cache_r017')
    parser.add_argument('--out',type=m.pathlib.Path,default=m.HERE/'sahu_r017')
    args = parser.parse_args()
    groups = m.split(args.input,include_reserve=True)
    info = m.json.loads((m.OLD/'input.json').read_text())
    raw = []
    for key in ['signal','background']:
        path = args.input/m.pathlib.Path(info[key]).name
        raw.append([s for s in path.read_text().upper().splitlines() if len(s)==80 and set(s)<=set('ACGT')])
    with (m.OLD/'paired_source_rows.tsv').open() as stream:
        ids = [int(row['source_row']) for row in m.csv.DictReader(stream, delimiter='\t')
               if row['split']=='confirm']
    assert len(ids)==5000
    previous = [col[i] for i in ids for col in raw]
    references = [s for name in ['discover','confirm'] for row in groups[name] for s in row[1:]]
    lock = m.json.loads((OLD/'locked.json').read_text())
    cuts, changes, dropped = [], [], []
    for panel,other in [('reserve','evaluate'),('evaluate','reserve')]:
        seq = m.encode([s for row in groups[panel] for s in row[1:]])
        other_seq = [s for row in groups[other] for s in row[1:]]
        d = near(seq,m.encode(references+previous+other_seq))
        x,f = sr.data(args.cache,panel)
        for i in np.flatnonzero(d<=8):
            dropped.append(dict(panel=panel,pair_index=i,source_row=groups[panel][i][0],substitutions=d[i]))
        for radius in (0,4,8):
            mask = d>radius
            result,comp = sr.summarize(panel,x[mask],f[mask],lock)
            cuts.extend(dict(radius=radius,**r) for r in result)
            changes.extend(dict(radius=radius,pairs=int(mask.sum()),**r) for r in comp)
    m.write(args.out/'filtered_predictions.tsv',cuts)
    m.write(args.out/'filtered_contrasts.tsv',changes)
    m.write(args.out/'neighbours.tsv', dropped)


if __name__=='__main__':
    main()
