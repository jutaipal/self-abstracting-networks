"""Paired test of reversible soft thresholding after the source pull ends."""
import component as c

PENALTY = .025


def evaluate(spec, poison=False):
    output = []
    for l1 in (0., PENALTY):
        rows = c.evaluate(spec,poison=poison,l1=l1)
        for seed,t,arm,*values in rows:
            if arm in ('base','pull','local','svd','svd_local','wrong_local','global_scale','init'):
                if l1 and arm=='base':
                    continue
                output.append((seed,t,('sparse_' if l1 else '')+arm,*values))
    return output


if __name__ == '__main__':
    c.write_batch('shrinkage',76101,32,evaluate,['weak','signal','null','perm'])
