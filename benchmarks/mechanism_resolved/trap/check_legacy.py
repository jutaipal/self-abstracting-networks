"""Exact probabilities for the slot cap in MR-TRAP, commit 5a2f4674."""
from fractions import Fraction as F
from math import comb

def binom(n, k, p):
    return comb(n, k) * p**k * (1-p)**(n-k)

# Nine p=1/2 indicators, eight p=.15 controls/nulls. Conditional on
# each count, hits are exchangeable within each group and eight survive
# uniformly if there is overflow. Joint[k] is P(k particular gates survive).
joint = [F(0) for i in range(4)]
overflow = F(0)
for i in range(10):
    for j in range(9):
        mass = binom(9, i, F(1, 2)) * binom(8, j, F(3, 20))
        n = i+j
        if n > 8:
            overflow += mass
        for k in range(4):
            survival = F(comb(8, k), comb(n, k)) if n > 8 else 1
            joint[k] += mass * F(comb(i, k), comb(9, k)) * survival
assert joint[0] == 1
_, p, q, r = joint
print("overflow probability", float(overflow))
print("P(R)", float(p))
print("P(R | A)", float(q/p))
print("E[2R-1 | A]", float(2*q/p-1))
print("E[2(R XOR A1)-1 | B]", float(4*(q-r)/p-1))
