"""Optional experiment writer for urHASA. No access to actual probe answers.

A world is a row of the experimenter's abstract state. Several rows may share
a label, for example a partition covering continuous nuisance values. A probe
returns an enclosure per row. Only pairs with different labels must separate.
"""
from dataclasses import dataclass
from itertools import combinations
import numpy as np

from .writer import UrHASA


@dataclass(frozen=True)
class Probe:
    word: tuple
    sensor: object
    low: np.ndarray
    high: np.ndarray


@dataclass(frozen=True)
class Plan:
    indices: tuple
    gap: float
    candidates: int
    pairs: int


class ExperimentalUrHASA(UrHASA):
    @staticmethod
    def probes(initial, actions, sensors, *, depth, limit=100000):
        """Breadth-first synthesis. Pure partial operations signal infeasibility with None."""
        if depth<0 or limit<1:
            raise ValueError("invalid search bounds")
        level = [((),initial)]
        unique = {}
        work = 0
        for length in range(depth+1):
            following = []
            for word,state in level:
                for key,read in sensors.items():
                    work += 1
                    if work>limit:
                        raise RuntimeError("experiment enumeration budget exceeded")
                    result = read(state)
                    if result is None:
                        continue
                    lo,hi = (np.asarray(a,dtype=float).copy() for a in result)
                    if (lo.ndim!=1 or not lo.size or hi.shape!=lo.shape or not np.isfinite(lo).all()
                            or not np.isfinite(hi).all() or np.any(hi<lo)):
                        raise ValueError("invalid response enclosure")
                    lo.flags.writeable = hi.flags.writeable = False
                    unique.setdefault((lo.tobytes(),hi.tobytes()),Probe(word,key,lo,hi))
                if length==depth:
                    continue
                for name,apply in actions.items():
                    work += 1
                    if work>limit:
                        raise RuntimeError("experiment enumeration budget exceeded")
                    next_state = apply(state)
                    if next_state is not None:
                        following.append((word+(name,),next_state))
            level = following
        return list(unique.values())

    @staticmethod
    def design(labels,probes,*,radius,max_readings=2):
        """Minimum readings (one or two), then maximize the smallest certified gap.

        For each pair take the maximum separation across the selected batch.
        Binary search on attainable margins uses exact set covers, not a greedy
        prefix. Empty output means no certified batch at the requested budget.
        """
        if max_readings not in (1,2) or not np.isfinite(radius) or radius<0:
            raise ValueError("invalid budget or radius")
        pairs = [(i,j) for i,j in combinations(range(len(labels)),2) if labels[i]!=labels[j]]
        def result(index=(),gap=0.):
            return Plan(index,float(gap),len(probes),len(pairs))
        if not pairs or not len(probes):
            return result()
        lo = np.stack([p.low for p in probes])
        hi = np.stack([p.high for p in probes])
        if (lo.shape!=(len(probes),len(labels)) or hi.shape!=lo.shape or np.any(lo>hi)
                or not np.all(np.isfinite(lo)) or not np.all(np.isfinite(hi))):
            raise ValueError("worlds and enclosures disagree")
        i,j = np.asarray(pairs).T
        gap = np.maximum(lo[:,i]-hi[:,j],lo[:,j]-hi[:,i])
        worst = gap.min(axis=1)
        k = int(worst.argmax())
        if worst[k]>2*radius:
            return result((k,),worst[k])
        if max_readings==1 or np.any(gap.max(axis=0)<=2*radius):
            return result()

        def cover(threshold):
            # A pair is sufficient iff its two bitsets have union equal to all.
            rows = np.packbits(gap>=threshold,axis=1,bitorder="little")
            masks = [int.from_bytes(r.tobytes(),"little") for r in rows]
            full = (1<<len(pairs))-1
            hard = int(np.argmin((gap>=threshold).sum(axis=0)))
            choices = [k for k,m in enumerate(masks) if (m>>hard)&1]
            for a in choices:
                missing = full ^ masks[a]
                for b,mask in enumerate(masks):
                    if mask & missing == missing:
                        return tuple(sorted((a,b)))
            return ()
        values = np.unique(gap[gap>2*radius])
        left,right = 0,len(values)
        selected = ()
        while left<right:
            mid = (left+right)//2
            trial = cover(values[mid])
            if trial:
                selected = trial
                left = mid+1
            else:
                right = mid
        if not selected:
            return result()
        return result(selected,values[left-1])

    @staticmethod
    def compatible(labels,batch,answers,*,radius):
        """Intersect rows first so each label retains the same nuisance cell."""
        if len(answers)!=len(batch) or not np.isfinite(radius) or radius<0:
            raise ValueError("invalid answer count or radius")
        ok = np.ones(len(labels),bool)
        for p,y in zip(batch,answers):
            if not np.isfinite(y):
                raise ValueError("nonfinite reading")
            ok &= (p.low-radius<=y)&(y<=p.high+radius)
        return tuple(dict.fromkeys(k for k,keep in zip(labels,ok) if keep))
