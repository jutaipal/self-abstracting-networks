# When should a family be tested before its members?

The [oracle audit](oracle_audit/README.md) preceded the [new pilot](README.md).
It separates a lack of information about which words belong together from
a lack of evidence for their effects. On seeds 42006–42010 the original
learner included a major variant for 98 of 105 active families in the
first quartile and only 24 of 105 in the last. Across 134 rare active
context effects, recovery was 17 for the original learner, 32 after
oracle completion of touched families, 78 for separate supplied variants,
120 for supplied groups and 120 for continuous oracle affinity. These
are descriptive counts on a generator with almost binary affinity.
The two oracle methods need not recover the same identities.

## A restricted calculation with an explicit search cost

Consider a fixed list of G candidate groups, with m independent,
unit-variance normal scores in the true group. Null group statistics
are standard normal under the global null. Within-group independence
is enough for the normalized sum. Overlap between different groups
does not invalidate a union bound. With common signed mean u per
true member the normalized group sum has mean sqrt(m) u. A two-sided
threshold t(G) = sqrt(2 log(2G/alpha)) controls the global-null
probability of any exceedance by alpha. To have at least 1-beta
power for this particular group it suffices that

    sqrt(m) |u| >= t(G) + Phi_inverse(1-beta).

Compare the corresponding sufficient condition for a particular member
screened among D singletons. For m=4, D=131072, G=10616832, alpha=.05,
and beta=.2 the sufficient mean per member is about 3.57 versus 6.40.
This compares conservative thresholds for one designated group and
one designated word. Any-member success and top-64 ranking are
different events. A weak member is not automatically undetectable.

For unequal signed means mu, the grouped noncentrality is
(|sum mu_i| / sqrt(m)). Its squared fraction of the available matched
signal is squared cosine with the constant vector. Sign cancellation
can make the group invisible. A signed context can rotate a cancelling
contrast into an observable sum. A new task may require an entirely
different contrast, explaining why storing distinctions can have value.

These bounds do not calibrate the empirical search. Word supports
overlap, scores depend on learned residuals and counts, low-support
distributions need care, and no multiplicity correction was used for
the 96 selected channels. The next discriminating comparison should
vary the coherence and size of unknown families independently of
support, allow exceptions within the same task, and reserve independent
groups for confirmation. Compare with continuous shrinkage and
extraction-only controls with identical historical information.
