import Std
namespace Shared
-- Each candidate denotes a complete subgraph mask and predicate (or fallback).
structure Plan where
  payload : Nat
  residual : Nat
  members : Nat
  predicate : Nat
  work : Nat
  loss : Nat

def bits (p : Plan) := p.payload+p.residual+p.members+p.predicate
def feasible (p : Plan) (B E : Nat) := p.work ≤ B ∧ p.loss ≤ E

-- Fixed parent and predicate. The gate itself cancels on extending the mask.
theorem extend (payload pred oldBits newBits oldLoss newLoss : Nat) :
    payload+newBits+pred+newLoss < payload+oldBits+pred+oldLoss ↔
    newBits+newLoss < oldBits+oldLoss := by omega

-- k+1 copies vs one, with potentially different membership and residual costs.
theorem share (k gate sharedIDs splitIDs together separate : Nat) :
    gate + sharedIDs + together < (k+1)*gate + splitIDs + separate ↔
    sharedIDs + together < k*gate + splitIDs + separate := by
  rw [Nat.succ_mul]
  omega

end Shared
