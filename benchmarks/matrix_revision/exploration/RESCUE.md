# Independent test of recovery after low initial support

The post hoc diagnostics of the 16 paired seeds found that among 17
true candidates in wide with initial probability below .10, screen
recovered 0, tangent 11, damped 9 and still 0 by the half-error rule.
In edge just one feature met that criterion. The descriptive result
motivates this independent test and is excluded from it.

Freeze the same tangent, screen and damped implementations. New seeds
8101–8124, severe 120:1, n=1024 and n=256. Offsets are now independent
Uniform[−.45,.45] in radians on **every** unsupplied candidate, independent
of support, labels and initial coefficients. Same angle range for both
sample sizes. No redefinition after seeing counts. Compare early screening
to full attention, then late damping. Use the **same** initial probability
computed by the point probe before any proposal search, threshold .10.
Count half-error recoveries of these initially weakly supported genuine
responses. Report totals and a seed-clustered paired bootstrap of the
difference in fractions, with a separate count of contributing seeds.
No detector-level significance tests. Report all-true hidden and net
skill, all 42 decoy losses and clean MSE, along with numbers of decoys
whose predicted response power exceeds half the mean power of the
three true hidden interventions on the same independent rows. This
diagnostic measures large false responses, not a significance call.
The primary endpoint is the conditional recovery fraction difference
at n=1024, subject to improvement in aggregate net skill and prediction.
At n=256 low support may instead signal inadequate information.
