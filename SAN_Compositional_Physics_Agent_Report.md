# SAN Compositional Physics & Experimental Falsification — Agent Companion Dossier

- **Branch:** `unified-self-abstractor-api` (indexed on `main`)
- **Human Brief PDF:** `SAN_Compositional_Physics_Brief.pdf` (4 pages, house style)
- **Lean 4.16.0 Verification (`-DwarningAsError=true`, `0 sorry`):** 9 modules, **60 theorems** (`32` constructive with zero `Classical.choice`):
  1. `adversarial_self_abstractor/proofs/StepwiseTimeEvolutionTheory.lean` (7 theorems)
  2. `adversarial_self_abstractor/proofs/InformationWindConservationTheory.lean` (7 theorems)
  3. `adversarial_self_abstractor/proofs/CompositionalPhysicsClosureTheory.lean` (9 theorems)
  4. `adversarial_self_abstractor/proofs/PositionMomentumWormholeUncertaintyTheory.lean` (5 theorems)
  5. `adversarial_self_abstractor/proofs/SharedIdentityPhysicalCostTheory.lean` (9 theorems, incl. Astra additive-vs-multiplicative scale theorems)
  6. `adversarial_self_abstractor/proofs/LocalIdentityTransportGaugeTheory.lean` (7 theorems: Z/4Z + S_3 holonomy, Kintsugi obstruction, 3D cube Bianchi `div B = 0`)
  7. `adversarial_self_abstractor/proofs/HigherOrderScramblingEntropyTheory.lean` (5 theorems: reversible 3-bit scrambler, 1- & 2-body blindness, `1+N(N+1) < 2^N`)
  8. `adversarial_self_abstractor/proofs/DiscreteDiracLightConeTheory.lean` (6 theorems: Z[i] Dirac coin unitarity, reversibility, exact causal cone `|x|<=R+t`, Slater Pauli antisymmetry)
  9. `adversarial_self_abstractor/proofs/NestedCompressionRenormalizationTheory.lean` (5 theorems: finite RG semigroup, conserved-charge survival at arbitrary depth `k`, 1-step dipole annihilation, meta-dictionary nested MDL win, scale-invariance fixed point)

## Key Verified Parameter Fits (Real Data, Strict Outer Holdouts)

- **Cosmology (Pantheon+SH0ES, 957 dev / 516 outer):**
  - M1 (BIC winner, `443.1`, outer RMS `0.1451 mag`): `H0 = 72.9229 +/- 0.3564 km/s/Mpc`, `Omega_m = 0.3433 +/- 0.0242`
  - M3 (`w0, wa`): `BIC = 462.4`, outer RMS `0.1457 mag` (overfits).
- **Nuclear Matter (IAEA AME2020, 1,740 dev / 747 outer):**
  - M0 (`k=1`): outer RMS `50.135 MeV`
  - M1 (`k=4`, surface+Coulomb+Pauli): outer RMS `3.314 MeV` (`a_V=15.49896, a_S=17.14041, a_C=0.70049, a_A=22.69578`)
  - M3 (`k=9`): outer RMS `1.683 MeV`
  - M4 (`+ Casten valence Pauli Np*Nn`): outer RMS **`1.3013 MeV`**; blind UMGP residual `+197.08 bits`, outer R² `0.2829`; SAN `0` shuffled-null FP.
- **Quantum Atoms (NIST H I, n<=10 dev / n>10 outer):**
  - M1 (`k=1`, BIC winner `4.75`): `R_H = 109678.79274 +/- 0.00787 cm^-1`, outer RMS `0.0171 cm^-1`
  - M2 (`+ Dirac 1/n^3`): BIC `5.20`, outer RMS `0.0042 cm^-1`; M3 (`+ 1/n^4`): overfits (`0.0054 cm^-1`).
- **Neutron Stars (J0740 + 3 NICER + GW170817, exact TOV+k2):**
  - M0 (`cs2=1/3`): `chi2=12.81` (fails J0740 at `1.90 Msun`)
  - M1 (`cs2=0.80`, BIC winner `4.79`): `chi2=3.18`, `M_max=2.83 Msun`, `R(1.42)=11.42 km`, `R(2.08)=12.47 km`, `Lambda(1.4)=514`.

## Ready-to-Submit QPU Circuits & Noisy IBM Heron (`ibm_torino`) Verification

- OpenQASM 3.0 files in `benchmarks/oblique_discovery/qasm_circuits/`:
  - `exp4_10q_f56_scrambling_loschmidt.qasm`
  - `exp4_closed_4q_sink_cliff_d5.qasm`
  - `exp1_shared_identity_M16_K4_REAL.qasm`
  - `exp1_shared_identity_M16_K4_FOLDED_CTRL.qasm`
- Calibrated noisy Heron verification (`p_2q=0.0041`, `p_ro=0.0150`, `8,000` shots):
  - Forward scrambled ONLY: `max_1body_MI = 0.0001`, `max_2body_MI = 0.0009`
  - Forward + Loschmidt echo: `q0_acc = 0.9643`, `recovered_MI = 0.7774 bits`
  - Closed 4-qubit sink cliff: `d=1..4` failure `1.9%-2.4%` -> `d=5,6` failure **`50.0%`**.
