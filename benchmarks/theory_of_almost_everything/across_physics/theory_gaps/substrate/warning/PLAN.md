# Past-only warnings and optional measurements

2 January 2027 · rsgl-replicated-graph-injection · start 63e7784c

Check the four additional Kael theory files since 9629852e, numerical Fourier controls, synthetic depth, lattice and structural cost examples. Keep their branch unmodified.

New physical benchmark from the UCI wrist accelerometer collection. Use the [Walk directory](https://github.com/Anjin-Liu/ConceptDriftDatasets/tree/32048078fcdce2f639c882b4d92c2c1d1f019d77/RealWorld/ADL_Dataset/HMP_Dataset/Walk) and [Git blob IDs](inputs.git). First two chronological records per available person. Development f1, f2 and m1–4. Test f3 and m5–7. Only development signals were accessed to choose this design, including a look at counts of wind-up errors at candidate tolerances. Use raw counts without smoothing. Never cross files.

One decision sees the latest three tri-axial samples through time t. Predict y at t+2 by persistence. A warning at t predicts whether its error will exceed 3, 6 or 12 counts. Evaluate thresholds on absolute changes over 1 or 2 samples along each axis, deviations from midscale and maxima over axes. Use urH-ASA to compose readings. Optimize training balanced accuracy, then fewer alarms. Test discrimination, false alarms and 39 paired within-run circular shifts with re-selection, seed 872383. Compare a last-change trigger. No test tuning.

Separately optimize purchases. A trigger may request a 1–6 bit prefix of y at t+1 before t+2. Predict by the prefix midpoint if requested. No access to target, future errors or future measurement at trigger time. Measure exact minimum cost with zero violations in this class. If impossible report infeasibility and the fewest errors then least cost. Charge a literal program once, model bytes, six current bits per episode, conditional flag and any requested bits. Compare never, always full, and every fixed prefix. Report misses rescued and induced, full runs, overlapping histories, and post hoc best available plans. Prove identifiability limits, a conditional minimum and the effect of model costs in Lean. Each tolerance is a separate service. No paid runs.
