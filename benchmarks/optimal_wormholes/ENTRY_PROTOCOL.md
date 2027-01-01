# Should the search start? | 1 January 2027

Parent `dc68748b0b949c330a9609bb5688f2d4a0d0450a` on `optimal-wormhole-theory`. Freeze the [single-problem](SINGLE.md) controller as comparator, including its original 55 losses, 105 strict wins and two ties at budget 2,048 and price 1/2. Preserve the nested grammar, literal price, capacity, error bound and probe order. No past results, case identities or labels enter the live decisions.

## Two tests

1. Establish the limit of a paid veto that can only issue literals or run the original method. Any extra paid decision that returns literals incurs a strict loss at positive price. Test the obstruction on the all-forced exact case detected during setup. Do not turn a paid rejection into a cost-free tie.
2. Let the decision pass return a legal fallback. For each row independently price a fresh inline leaf against a literal, with no reuse, merges or retention yet. Charge a full two-unit assessment per row plus one decision, even on decline. Keep deployment and construction charges. Attempt the same nested search only when (i) the next block fits, (ii) even its worst return preserves a strict win over immediate literal output, and (iii) the previous minimax continuation test favours it. Stop on a tie. Start with n+1 probes and double as in the comparator. A dimension or price veto at mandatory input setup may decline before the separate pass. Keep this distinct from a data-dependent veto.

## Checks and failure accounting

Compare the paid fallback alone, guarded expansion and the same expansion without the strict-win guard. Include a veto-only control. Verify the fallback by enumerating every binary row assignment and the final winners against exhaustive programs. Include the cost of any rejected work. Repeat the prior grid of all 81 four-row words, e in {0,1}, four budgets and four prices, plus the original boundary examples. Test additional, disjoint numerical inputs and decision-cost sensitivity. Report identities and magnitudes of prior wins, losses and ties separately. Check entry versus outcomes in hindsight and retain any negative findings. Replay the compiled solver twice, check decoding, and audit the Lean proofs.

A retained strict win is a lower total cost than literals on the same job. Report separately whether it also beats the prior cost. The hard target requires zero losses while preserving all 105 prior strict wins. A positive marginal fee and an incompressible input may rule that out.
