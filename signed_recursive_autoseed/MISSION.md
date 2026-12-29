# Mission: Recursive Signed Autoseed (`signed-recursive-autoseed`)

## 1. Objective
Develop and rigorously falsify a **domain-independent mathematical operator** for discovering hierarchical structure through **statistically supported excesses AND deficiencies** (including completely absent expected events, negative shoulders inside enriched regions, and zero-marginal interactions) relative to level-specific structural nulls, coupled to an MDL-gated interpretable generative model and an independent adversarial residual proposer.

## 2. Core Design Invariants (Grounded in `lean4_autoseed` & `AGENTS.md`)
1. **Strict Separation of Engine vs. Domain Adapter:** `signed_recursive_autoseed/engine.py` contains **zero** music, genomics, or vision logic; domain semantics live strictly in thin adapters (`music_adapter.py`).
2. **Global Discrepancy vs. Local Neighbourhood Contrast:** Never equate raw additive 3-point curvature with a shoulder feature (refuted by Lean 4 `gaussian_tail_and_bell_paradox` and `exponential_skirt_is_negShoulder`). Always normalize by the structural null $Q$ first ($\delta_i = \log\frac{c_i + \alpha_0}{\lambda_i + \alpha_0}$, plus exact Poisson deviance $z^{\text{glob}}_i$ that stays finite at $c_i = 0$), then apply the normalized weighted graph Laplacian $L_{\tilde{W}}(\delta)$ to separate global enrichment/depletion from local peaks, craters, and shoulders.
3. **Mandatory Support Floor for Depletion:** Absent or depleted patterns are testable *only* where expected null count $\lambda_i \ge \lambda_{\min}$, preventing sampling-zero mirages.
4. **Zero-Discovery Discipline:** Never silently promote unsupported fallback candidates (Lean 4 `silent_fallback_destroys_fwer`). On pure null data, returning `0` discoveries is the required behavior.
5. **No Premature Irreversible Abstraction:** Recursive levels retain direct access to lower-level features alongside higher-level signed activation maps (including *expected-but-absent* omission channels) so **zero-marginal interactions** (e.g., XOR / conditional coupling with neutral L0 marginals) remain discoverable.
6. **Level-Specific Structural Nulls:** Level-$l$ nulls preserve all established lower-level structure (e.g., L0 marginals & block autocorrelation, or L1 transition structure) while destroying only the target level-$l$ relation.
7. **Strict Discovery vs. Independent Confirmation Split & MDL Gate:** Candidate discovery runs strictly on Discovery data; significance is audited with dependence-preserving permutations + BH-FDR; generative rules are accepted only when they improve held-out Confirmation NLL AND Total MDL.

## 3. Invariants vs. Current Crutches (Handoff Notes for Stronger Future Models)
- **Hard Invariants:** Split-by-unit Discovery/Confirmation separation; support-floor gating for absent events; zero-discovery permission; matched exchanged-answer falsification for musical Q–A coupling; treating related arrangements (Track AP's 3 WAVs) as **one single related family**, never independent replicates.
- **Current Crutches (Replace When Stronger Compute/Models Permit):**
  - *Discretized symbolic/state interface:* Continuous audio/manifold streams are currently quantized into interpretable symbolic/feature states before applying `engine.py`. **Replacement trigger:** When continuous signed Riemannian/kernel conditional-dependence estimators achieve calibrated FWER at $d > 20$ without density-estimation collapse.
  - *Pairwise + targeted 3-way interaction search:* Exhaustive $k$-way search beyond $k=3$ is capped by combinatorics; adversary-guided candidate proposal bridges higher-order gaps. **Replacement trigger:** Tensor/sparse-Fourier or neural-gradient-proposed interaction discovery with exact post-selection inference.
  - *Greedy forward MDL rule selection:* Optimal joint subset selection over correlated signed rules is NP-hard; we use greedy MDL forward selection + backward pruning.

## 4. Validation & Falsification Protocol
1. **Domain-Independent Synthetic Suite (`validate_synthetic.py`):**
   - Planted 3-level hierarchy (L0 motifs → L1 ordered/spaced/transformed pairs → L2 composition)
   - Depleted anti-motifs, completely absent expected events, and negative shoulders inside enriched families
   - Pure zero-marginal interactions (XOR / conditional coupling where L0 marginals equal null!)
   - Pure noise / null controls (verifying empirical FPR $\le \alpha$ and zero-discovery behavior)
   - 4-way ablation: `Positive-Only` vs. `Negative-Only` vs. `Non-Recursive Signed` vs. `Recursive Signed Autoseed`
2. **Music Application (`music_adapter.py`):**
   - Audit Track AP (`run_track_ap_g3_duet_and_trio_authentic.py`) and its 3 WAVs (treated as **one related family**) — diagnosing structural deficits beyond sound synthesis (silence/anticipation, genuine Q–A dependence, variation, resolution, long-range thematic development).
   - Matched Exchanged-Answer Falsification: compare genuine `(Q_i, A_i)` pairings against matched exchanged `(Q_i, A_j)` answers.
   - Independent real-corpus confirmation on public-domain Mozart & Haydn string quartets (split by entire compositions into Discovery vs. Confirmation), including iterative MDL modeling and fresh independent adversaries.
