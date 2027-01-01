"""Finite, paired marker interventions for urHASA. No access to application metadata."""
from __future__ import annotations

from dataclasses import dataclass
from typing import Callable

from .terms import Language, Op
from .writer import UrHASA


def pulse(support: int, mask: int) -> int:
    """An observable marker passes if any enabled path carries it."""
    return int(bool(support & mask))


def compare(a: int, b: int) -> int | None:
    """Index of the strictly larger support, without ordering incomparable sets."""
    if a == b:
        return None
    if a | b == a:
        return 0
    if a | b == b:
        return 1
    return None


@dataclass(frozen=True)
class Experiment:
    survivors: tuple[tuple[int, ...], tuple[int, ...]]
    # Design, two readings, and remaining candidate counts.
    transcript: tuple[tuple[int, int, int, int, int], ...]

    @property
    def supports(self):
        if all(len(s) == 1 for s in self.survivors):
            return tuple(s[0] for s in self.survivors)
        return None

    @property
    def orientation(self):
        return None if self.supports is None else compare(*self.supports)


def rank(mask, versions):
    # Each hypothesis pair makes a deterministic prediction. The first
    # objective minimizes the worst remaining number of pairs. The second
    # maximizes the number predicting unequal readings. Prefer sparse probes.
    (a,b),(c,d) = [split_counts(mask, group) for group in versions]
    return max(a,b)*max(c,d), -(a*d+b*c), mask.bit_count(), mask


def split_counts(mask, group):
    n1 = sum(pulse(s,mask) for s in group)
    return len(group)-n1, n1


def identify(n: int, measure: Callable[[int], tuple[int,int]], *,
             budget: int, schedule=None) -> Experiment:
    """A fixed schedule is optional for controls. Empty data never break a tie."""
    if not 1 <= n <= 10 or budget < 0:
        raise ValueError("expected 1..10 paths and a nonnegative budget")
    versions = (tuple(range(1<<n)),)*2
    transcript = []
    fixed = None if schedule is None else iter(schedule)
    for _ in range(budget):
        if all(len(s)==1 for s in versions):
            break
        if fixed is None:
            score = min(rank(q,versions) for q in range(1,1<<n))
            if score[0] == len(versions[0])*len(versions[1]):
                break
            mask = score[-1]
        else:
            mask = next(fixed,None)
            if mask is None:
                break
        if not 0 < mask < 1<<n:
            raise ValueError("invalid mask")
        outcome = measure(mask)
        if len(outcome)!=2 or any(x not in (0,1) for x in outcome):
            raise ValueError("expected two binary readings")
        versions = tuple(tuple(s for s in group if pulse(s,mask)==y)
                         for group,y in zip(versions,outcome,strict=True))
        transcript.append((mask,*outcome,len(versions[0]),len(versions[1])))
        if not all(versions):
            break
    return Experiment(versions,tuple(transcript))


def channels(supports):
    """Select the lowest common and separating coordinates for a binary interface."""
    if supports is None or compare(*supports) is None:
        return None
    a,b = supports
    shared, contrast = a & b, a ^ b
    if not shared:
        return None
    return shared & -shared, contrast & -contrast


def observed_language(supports):
    ports = channels(supports)
    if ports is None:
        raise ValueError("no identified common and distinguishing input")
    u,v = ports
    ops = tuple(Op(f"p{i}", 2, lambda x,y,s=s: pulse(s,x*u | y*v))
                for i,s in enumerate(supports))
    return Language.finite("observed", (0,1), ops)


def compile_experiment(result: Experiment, target: Language):
    """Translate the identified Boolean functions. The reverse can be partial."""
    if channels(result.supports) is None:
        return None
    return UrHASA.fit(observed_language(result.supports), target, max_ops=4,
                       budget=1000, rounds=3)
