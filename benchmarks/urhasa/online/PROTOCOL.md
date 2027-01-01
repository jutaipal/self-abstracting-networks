# Online experiment design pilot · 1 January 2027

Frozen after unit checks and development runs on unary Boolean descriptions
with six offered probes at budgets 8, 10 and 12. No learned parameters or
historical readings. Two unknown unary tables and an unknown value map give
32 possible worlds. The two pairing queries are complements. Offer the
four table cells and one pairing. Evaluate the six initial tasks defined
by the identity, the native operation and its square in each direction.

- Set risk 1/10 and translation error e to 0 or 1/2 (one of two inputs).
  Evaluate every budget 0 through 10 at unit prices. Repeat with a
  pairing costing two. First visits and repetitions both count. Freeze
  the design distribution to uniform worlds and a uniform common flip
  probability from 0 to 1/2. Maximise expected certified coverage, then
  minimise expected spend, then prefer menu order. This objective changes
  the earlier fixed-cap minimax problem. A bound on the true noise
  probability is not supplied. The common binary flip model is supplied.
- Independently integrate the design law by polynomial expansion. Solve
  the whole finite design problem by an exhaustive recurrence using
  per-probe signed counts, recomputing semantics directly. Check the
  optimal scores, the two classes of first move and charge accounting.
  Enumerate all affordable fixed batches including repetitions. Compare
  against the best batch without repetitions, a cyclic sweep and spending
  everything on one probe. Report stops, agreement, strict improvements
  and losses. Do not infer population significance from overlapping budgets.
- At budget 10, replay each adaptive policy in each hidden world on
  every feasible answer path. Include stopping before exhaustion. At
  p = 0, 0.02, 0.1, 0.25 and 0.5 integrate exactly over answer streams.
  Check the probability of excluding truth at any prefix, the count and
  rate bounds, paid repeat and new costs, and erroneous translations
  against native tables. Test repeated systematic faults by fixing each
  probe's error bit once for the whole run, with probability 0.1. The
  latter violates the model. Preserve null and adverse outcomes.
- Use exact enumeration in place of random sampling and compare two
  hash seeds. Save the executable replay, policy trees, hidden truth,
  per-world scores and budget curves. Keep resources separate from
  acquisition cost. Compare the observed costs with the original pilot
  that used 1,558 archived readings only as a resource reference. The
  tasks differ and their coverage scores are not interchangeable.

## Follow-up after the 44 budget rows

The best fixed batch fixes both the allocation and the identities of
probes. To separate these effects, allow an adaptive competitor to
choose the identities, sequence and stopping time under separate caps
for new and repeat spending. At budget ten and unit prices, enumerate
all integer caps K on new spending and 10−K on repeat spending. Neither
allocation can borrow unused money from the other. Compare the best of
these policies with the single flexible account, at both tolerances.
Record ties and restrict conclusions to this stated definition of a
fixed allocation.
