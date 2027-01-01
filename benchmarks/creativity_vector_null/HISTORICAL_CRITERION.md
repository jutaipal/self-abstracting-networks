# Can early departures predict later adoption?

Proposed test, 1 January 2027. The [labelled noise audit](README.md) established a failure case for the original variance decomposition. No prospective validation is claimed here.

> A visionary direction is one that is orthogonal to established creative directions **at the time of its appearance**, but subsequently becomes an ordinary direction for independent creators.

This is an operational hypothesis about diffusion. Artists may have good ideas that are never adopted. A common external shock can also produce widespread adoption without direct influence.

## Prospective test using historical records

1. Freeze the feature extractor, scaling, style assignments, number of ordinary directions and tuning before a date cutoff. Use discovery-era material to set the forecasting horizon. Reserve a final era with no overlapping artists, collaborations, covers or reissues. Never train the representation on the reserved era.
2. Score an arriving work relative to a local baseline fitted on older works. Separate the variation between styles and the ordinary variation within styles. Calibrate the remaining direction against a matched noise model retaining style, artist clusters and measurement covariance. Allow an empty set of candidate directions. Charge all searches, including the choice of rank, to the calibration.
3. Freeze each proposed signed displacement before examining later works. Measure the change in its projection onto ordinary directions fitted on later independent artists, the increase in between-artist prevalence in the predicted direction and the predictive log score on another held-out set. Report intervals by artist and era. A larger subspace alone can raise projection energy.
4. Compare with equal-budget random directions in the complement, residual principal components, continuation of historical trends, and candidates matched for initial distance and exposure. Include time reversals and artist-block nulls matched by release period, genre and recording technology. Report all horizons and failures.
5. Reject the predictive interpretation if early departures do not anticipate independent adoption beyond these controls. Keep this separate from whether the variance shares sum to one.

For scientific prediction the analogous test is whether a residual that initially appears outside the current feature vocabulary becomes a reusable operation on independent tasks. Code length, held-out predictive gain and failures under misleading priors can distinguish reuse from an expensive re-description of existing features.
