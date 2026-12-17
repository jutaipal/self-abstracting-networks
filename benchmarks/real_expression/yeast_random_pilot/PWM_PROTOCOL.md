# Position-tolerant PWM follow-up — protocol

17 December 2026. Same pinned measured yeast data as PROTOCOL.md;
fresh row shuffles 27201–27203 (same library, not independent
biological validation; previous results motivated this design).
Same 1800 D / 500 C / 400 V / 630 T and oriented short baseline.
Same recursive canonical exact64 seeds. All motif models use
64 channels, max over positions and both orientations, no explicit
position. For a seed, define a 6x4 additive log-affinity matrix:
seed-base entries zero, others initially log(.15). Feature =
exp(max window log affinity). This is a PWM-like energy matrix,
not a calibrated binding probability or a nucleotide frequency PWM.
Compare exact64, fixed uniform mismatch affinity .15, and fitted
matrices. Learn nonseed entries on D only using joint ridge5
profiled squared-error descent: alternating ridge and a diagonal
damped gradient proposal (max-window subgradient, seed-base
entries fixed, other entries bounded log(.01)..0, maximum change
.75), four steps, try full then half step, accept only if D
penalized objective decreases. Include shrinkage cost 2 per squared
log-affinity change relative to initial matrix in the objective.
All coefficients refit after accepted updates. No test tuning.
The matrix can only relax/tighten preferences around fixed seed,
not change length or learn arbitrary orientation/spacing.

Partial revision: rank the 64 fitted PWM replacements by D loss
reduction with fixed coefficients of the original exact model;
compare nested prefixes 0,8,16,32,64 on C, jointly ridge5 refit
each. Choose one, then freeze matrices. Final all model fits on
D+C, ridge selection on V. All short/exact/PWM models use
alpha 1,5,20,80,320; full supported 6-mer ridge additionally
1280,5120 (stronger control, previous upper-edge issue). Report
test MSE, R2, r, selected bank, fitted matrices, training objective
trace, chosen prefix and feature dimensions. Main comparison:
learned and mixed PWM vs exact and fixed affinity; full ridge
and short control. Keep negative results. No explicit positional
features, orientation-specific affinities, interaction or larger
training library yet. No matched total compute or actual speed
test; 64 matrices have more shape parameters than 64 exact words.
This is a small measured-expression pilot, not CNN superiority
or biological binding recovery. 
