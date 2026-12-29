"""Minimax paths on a concrete edit graph. All path comparisons are exact."""
import csv
from fractions import Fraction as Q
from heapq import heappush, heappop


def path(values, shortcuts):
    # Contract equal-support states, allowing a free amplitude refit.
    best = {0: values[0]}
    queue = [(values[0], 0, [0])]
    while queue:
        peak, a, trace = heappop(queue)
        if peak != best[a]:
            continue
        if a == 14:
            return peak-values[0], trace
        for b in values:
            if (a ^ b).bit_count() == 1 or (a == 0 and b in shortcuts):
                score = max(peak, values[b])
                if b not in best or score < best[b]:
                    best[b] = score
                    heappush(queue, (score, b, trace+[b]))
    raise AssertionError("target unreachable")


def main():
    with open('landscape.csv',encoding='utf8') as f:
        data=[r for r in csv.DictReader(f) if r['common']=='0']
    with open("barriers.csv","w",newline="",encoding="utf8") as output:
        out=csv.writer(output,lineterminator="\n")
        out.writerow("code reserved price move from_cost to_cost height path".split())
        for code in ('bits','rankbits'):
            pair_cost = 8 if code=='bits' else 7
            final = 11 if code=='bits' else 8
            for reserve in (0,1):
                for price in (Q(0), Q(1,10), Q(1,4), Q(4,11), Q(1,2), Q(1)):
                    values={}
                    for row in data:
                        mask = int(row['mask'])
                        if not reserve and mask and row['amp']=='0':
                            continue
                        value = int(row['mse121']) + price*int(row[code])
                        values[mask] = min(value,values.get(mask,value))
                    assert len(values)==93
                    for name,edges in [('single',()),('wrong',(224,)),('correct',(14,))]:
                        height,trace=path(values,edges)
                        end=max(0, final*price-4)
                        bound=0 if name=='correct' else pair_cost*price + (1-reserve)
                        assert height==max(end,bound)
                        out.writerow([code,reserve,price,name,values[0],values[14],height,
                                      ' '.join(map(str,trace))])
    print("Checked 72 exact minimax paths (93 supports, unrestricted amplitude refit within each support).")


if __name__=='__main__':
    main()
