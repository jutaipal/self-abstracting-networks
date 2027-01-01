# A bound on what the data alone can decide

The skewed zero-mean experiment raises a question that calibration on Gaussian noise cannot settle. Can a finite learner reliably distinguish a nonzero mean from a zero mean under **arbitrary** rare responses?

No. This is a finite counting version of the classical nonexistence phenomenon of [Bahadur & Savage, 1956](https://doi.org/10.1214/aoms/1177728077). The finite construction below is sufficient for this application. No novelty claim is intended.

Take any integer response x. Offer k tickets returning x and one returning −kx. The conditional mean is zero even given x. Perform this replacement independently at n rows, retaining every input, mechanism, descriptor and experimental group. In the absence of a rare ticket, the entire observed panel is identical to the alternative. In particular any graph search, injected prior or model-selection procedure gives the same decision on those panels, given the same random state.

Write P for its original probability of reporting a mean effect and $Q_k$ for that probability under the modified null. Counting the unchanged tapes gives

$$Q_k \ge P\left(\frac{k}{k+1}\right)^n.$$

There is no common bound on the possible sizes across k. A uniform guarantee $Q_k\le\alpha$ for every k therefore implies $P\le\alpha$. This is not a claim that every zero-mean construction is difficult to recognise. At 5% contaminating mass the behaviour of a particular estimator can still be improved. The impossibility concerns **uniform** guarantees over the whole class.

[CompensatingTail.lean](CompensatingTail.lean) encodes arbitrary finite weighted panels by duplication and an arbitrary nonnegative decision count for each panel. It proves centring, total ticket count, the unchanged-tape bound and the consequence above for rational thresholds, without invoking a limit. In denominator-cleared units let a be the scaled alternative count and b the allowed count. If a exceeds b, the finite choice $k=an+1$ and the union bound contradict uniform control. Each individual distribution in this construction has finite support, despite the lack of a **shared** bound. See [the Lean audit](results/tail_lean.txt).

For prediction, specify whether the target is the conditional mean, a typical value or the tail itself. If extreme measurements might encode a real mechanism, retain their identities. To claim control for a mean, supply a defensible common tail restriction or explicit symmetry, or limit the claim to the tested family. Clipping with an odd transform preserves a sign-symmetric null and can change the answer under skew. The [empirical counterexample](REFLECTION_RESULTS.md) demonstrates the difference.
