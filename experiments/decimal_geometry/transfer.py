"""Exploratory cross-prediction, conditional on a specified geometric interpretation."""
from math import isqrt
from pathlib import Path
import json

from inverse import N, S, render

ROOT = Path(__file__).resolve().parent
W = 10**(N+130)


def ceildiv(a,b):
    return (a+b-1)//b


def root_bounds(lo,hi):
    # Bracket the square root of every real in [lo,hi], in integer units.
    return isqrt(lo),isqrt(hi)+int(isqrt(hi)**2!=hi)


def polygon(programs):
    # Follow up only the recovered positive root of x^2 + c = 0. For a unit square
    # the half chord and adjacent projection must have the same length x/2.
    if len(programs)!=1:
        return None
    tag,a,b,c,sign = programs[0]
    if (tag,a,b,sign)!=(0,1,0,1) or -c-c!=4:
        return None
    lo,hi = root_bounds(-c*W**2,-c*W**2)
    sl,sh = cl,ch = lo//2,ceildiv(hi,2)
    n = 4
    # Inscribed and circumscribed regular n-gon perimeter divided by diameter.
    for step in range(301):
        lower = n*sl*S//W
        upper = n*sh*S//cl
        if lower==upper:
            return dict(doublings=step, sides=n, prediction=render(lower),
                        lower_ratio=[n*sl,W],upper_ratio=[n*sh,cl])
        cl,ch = root_bounds(W*(W+cl)//2,ceildiv(W*(W+ch),2))
        sl,sh = sl*W//(2*ch),ceildiv(sh*W,2*cl)
        n *= 2
    raise ArithmeticError("polygon enclosure did not converge")


def chord(programs):
    # w=exp(-a*t/2) f. Unit initial velocity and a unit frequency force
    # the phase point (w,w') to pass from (0,1) to (1,0) at quarter period.
    if not programs or any(tag!=1 or -a*a-4*b!=4 for tag,a,b in programs):
        return None
    u,v = (0,1),(1,0)
    d2 = sum((x-y)**2 for x,y in zip(u,v))
    return dict(endpoints=[u,v],prediction=render(isqrt(d2*S*S)))


def main():
    r = json.loads((ROOT/"results.json").read_text())
    d = r["discovered"]
    # Each function is passed only its source programs. With compatible hypotheses
    # the supplied geometric conventions alone also determine both values.
    forward = polygon(d["sqrt2"]["programs"])
    reverse = chord(d["pi"]["programs"])
    assert forward["prediction"]==r["scoring"]["pi"]["fixture"]
    assert reverse["prediction"]==r["scoring"]["sqrt2"]["fixture"]
    assert polygon(d["sqrt3"]["programs"]) is None
    assert chord([]) is None
    out = dict(square_to_half_turn=forward, half_turn_to_chord=reverse,
               incompatible_square_abstained=True)
    (ROOT/"transfer.json").write_text(json.dumps(out,indent=2)+"\n")
    print("Cross-checks passed for",N,"places,",forward["doublings"],"doublings")


if __name__=="__main__":
    main()
