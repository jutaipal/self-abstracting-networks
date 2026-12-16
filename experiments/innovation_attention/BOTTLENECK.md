# Low-dimensional bottleneck for attention to statistical memory

**Design constraint:** signal is hypothesized to be concentrated in low-dimensional reusable computational structures, while much sampling noise occupies a much larger effective search space. Memory attention must not bypass abstraction by permitting arbitrary high-dimensional feature or example retrieval. This is a central requirement, not an optional penalty. Genuine systematic effects and supported particulars must remain learnable; dimensionality alone does not distinguish truth from noise.

## Constrain the whole access path

1. Query using a small number of supported reusable primitives. For a bilinear memory M, use q=M^T U a with U an independently learned primitive basis and a a low-complexity coefficient vector. The resulting q is provisional evidence, not automatically an executable feature.
2. Bottleneck the returned computation, not just the query embedding. Candidate outputs should be factorizable into a small number of primitives, sparse compositions or low-rank modules, with an independently supported residual path. No unrestricted high-dimensional value vectors, sample-ID keys, or sample-specific trainable lookup table.
3. Account for the complexity of query construction, keys, routing, learned bases, number of searched combinations, output decoder and retained residuals. A one-dimensional query alone does not prevent memorization; a freely learned rank-one direction in d dimensions still has d-1 directional degrees of freedom. A collection of many rank-one features can memorize high-dimensional noise.
4. Provisional evidence may direct exploration, but structural acceptance requires independent confirmation or valid adaptive inference, accounting for dependence and multiplicity. Protect inactive/rare supported features and allow coordinated proposals for missing primitives. Use supplied TF vectors as availability gates rather than learning arbitrary gates or imposing competition through a global softmax.

## A statistical bottleneck

For a finite or countable candidate family with fixed weights pi_f >= 0, sum pi_f <= 1, and valid null p-values conditional on discovery, require p_f <= alpha*pi_f. The union bound controls the probability of any false acceptance at alpha, without independence between the confirmation tests. With code lengths L(f)=-log pi_f, the criterion is -log p_f >= log(1/alpha)+L(f). This is a complexity-weighted multiple-testing illustration, not a general neural training objective. A learned code or candidate family can be conditioned on independent discovery data; repeated reuse of confirmation data invalidates this simple argument unless additional error accounting is used.

The bottleneck is therefore on the number of independently adjustable or selectable computational directions, not merely layer width. Reduce degrees of freedom through abstraction and shared factors, but allow a genuine particular to expand the representation if independent evidence supports it. Use conditional evidence to distinguish new supported directions from redundant or already explained memory entries.

## Proposed decisive control

Compare unrestricted attention, narrow embeddings alone, reusable-primitive/rank-bottlenecked attention, and complexity-weighted bottlenecked attention plus independent confirmation. Include matched parameter, storage and search budgets; null memory, power-law genuine feature importance, shared and private mechanisms, correlated noise and stable systematic effects. Measure IID prediction, rare mechanism recovery, false discoveries, effective representation complexity, and ability to learn new primitives after graph abstraction. Separate the benefit of rank constraints from independent validation and noise-aware weighting. No new experiment has been run for this note.
