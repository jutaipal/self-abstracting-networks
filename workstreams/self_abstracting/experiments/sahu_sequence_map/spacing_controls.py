"""R015 controls fixed after R014 confirmation. Use the same cache as R014."""
import soft_spacing as m
import numpy as np

GROUPS = [[610, 899, 658], [341, 389]]
IDX = GROUPS[0] + GROUPS[1]


def hard(rows):
    """Recreate R012 binary hits directly for the five windows."""
    motifs = {matrix['seed']: matrix for matrix in m.CAT}
    names = {name for j in IDX for name in m.KEYS[j][:2]}
    chunks = []
    for k in range(0, len(rows), 512):
        seq = [s for row in rows[k:k+512] for s in row[1:]]
        x = m.encode(seq)
        hits = {name: m.affinity(x, motifs[name])[1] >= m.expit((3-1e-10)*np.log(2))
                for name in names}

        def ordered(a, b, g):
            offset = len(motifs[a]['counts'][0]) + g
            n = hits[b].shape[1] - offset
            return (hits[a][:,:n] & hits[b][:,offset:]).any(1)

        mat = []
        for j in IDX:
            a,b,g,h = m.KEYS[j]
            assert g == h
            mat.append(ordered(a,b,g) | ordered(b,a,g))
        chunks.append(np.column_stack(mat).astype(float))
    h = np.vstack(chunks)
    return h[::2]-h[1::2]


def banks(rows, cache, label):
    _, x, f = m.design(cache, label)
    pool = np.column_stack([f[:,idx].mean(1) for idx in GROUPS])
    return x, dict(unspaced=f[:,:0], five=f[:,IDX], hard=hard(rows),
                   minus1=f[:,np.array(IDX)-1], plus1=f[:,np.array(IDX)+1],
                   pooled=pool, family1=f[:,GROUPS[0]], family2=f[:,GROUPS[1]])


def main():
    parser = m.argparse.ArgumentParser(description=__doc__)
    parser.add_argument('input', type=m.pathlib.Path)
    parser.add_argument('--cache', type=m.pathlib.Path, default=m.HERE/'cache_r014')
    parser.add_argument('--out', type=m.pathlib.Path, default=m.HERE/'sahu_r014')
    args = parser.parse_args()
    groups = m.split(args.input)
    a, train = banks(groups['discover'], args.cache, 'discover')
    b, test = banks(groups['evaluate'], args.cache, 'evaluate')
    losses, accuracy = {}, {}
    for label, t in train.items():
        scale = np.maximum(np.sqrt(np.mean(t*t, axis=0)), 1e-12)
        beta = m.fit(np.column_stack([a, t/scale]))
        z = np.column_stack([b, test[label]/scale]) @ beta
        losses[label] = np.logaddexp(0,-z)
        accuracy[label] = (z>0).mean()
    table = []
    for label, loss in losses.items():
        row = dict(model=label, dimensions=train[label].shape[1], logloss=loss.mean(),
                   accuracy=accuracy[label])
        for ref in ['unspaced','five']:
            delta = losses[ref] - loss
            half = delta.std(ddof=1)*1.96/np.sqrt(len(loss))
            row.update({ref+'_gain':delta.mean(), ref+'_low':delta.mean()-half,
                        ref+'_high':delta.mean()+half})
        table.append(row)
    m.write(args.out/'controls.tsv', table)
    m.write(args.out/'hard_support.tsv', [dict(**m.key(j),
            discovery=int(np.count_nonzero(train['hard'][:,k])),
            evaluation=int(np.count_nonzero(test['hard'][:,k]))) for k,j in enumerate(IDX)])


if __name__ == '__main__':
    main()
