# Independent-Enrichment Connectome & RNN Motif Discovery (`autoseed_graph` v0.1.6)

**Date:** 2026-12-27  
**Engine:** `autoseed_graph` v0.1.6 (`e5091bd`)  
**Methodology (generalised from `motifscan`):**
1. **Grouped reciprocal-dyad-preserving null** (`randomized_reciprocal(..., group=(src_label, dst_label))`): swaps unidirectional edges and bidirectional (`A ⇄ B`) dyads separately within each cell-type pair (preserving asymmetric mutual orientations `A ⇄ B` and symmetric `A ⇄ A` degrees). Eliminates all `k >= 3` motifs explained purely by `k = 2` pairwise reciprocity, while auditing `k = 2` reciprocity explicitly.
2. **Parent-anchored vertical shard screening** (`vertical_shard=True` in `grow(..., shoulders=True)`): generalises `motifscan`'s parent-anchored shard score (`se_shard_parent` / `lm_shard_len`) and binomial-thinning conditional gate (`se_cond_supported` + `se_shard_mt`) to labelled graphs. For every candidate $M$ at level $k > k_0$ with selected induced parent(s) $P \subset M$:
   - Empirical-Bayes shrunk conditional rate $\hat{f}_0(P \to M) = \min\!\big(1, \frac{S_{\text{null}}(M) + c_0 q_{\text{struct}}(P \to M)}{S_{\text{null}}(P) + c_0}\big)$, where $q_{\text{struct}}$ is the exact empirical 1-edge presence fraction for dangling leaves and the configuration-model probability $1 - e^{-\lambda_{\text{ext}}}$ for multi-edge/2-node extensions.
   - Strictest parent-anchored vertical shard excess $S_{\text{vert}}(M) = \min_P (C_0(M) - \hat{f}_0 C_0(P))$ replaces raw excess for local-maximum & parallel-slope shoulder ordering at $k > k_0$, preventing dangling-leaf hitchhikers from becoming peaks or overshadowing closed circuits.
   - Requires both empirical-null FWER calibration (`p <= alpha`) on the residual shard excess and Bonferroni-corrected binomial-thinning significance (`p_vert <= alpha / n_vert_tested`) using $V_{\text{vert}} = \hat{\phi}_{\text{trim}} C_0(P) \hat{f}_0(1-\hat{f}_0) + C_0(P)^2 \frac{\hat{f}_0(1-\hat{f}_0)}{S_{\text{null}}(P)+c_0} + 1$.
3. **Physical neuron-overlap clustering** (`motif_families`, fast VF2): groups overlapping induced views of the same physical microcircuit module.

All runs used `n_null = 199`, `support = "mni"`, `shoulders = True`, `vertical_shard = True`, `alpha = 0.05`, `min_count = 4`.

---

## 1. Before vs. After: Dramatic Shadow Elimination

| Dataset | `v0.1.5` (edge null, no `vertical_shard`) | `v0.1.6` (reciprocal null + `vertical_shard=True`) | `k = 2` Reciprocity (obs / exp) |
|---|---|---|---|
| **Larval *Drosophila* whole (`>= 5`, `step=1`)** | 165 motifs (`k=3..6`, 47–76% hitchhikers) | **6 pure motifs (`k=3..5`, 2 families; ALL `d_min = 2`, 0 dangling leaves)** | `101 / 59.5` (**1.70×**) |
| **Larval *Drosophila* whole (`>= 5`, `step=2`)** | *(infeasible with hitchhikers)* | **14 pure motifs (`k=3..6`, 2 families; incl. stacked double bi-fan `k=6`)** | `101 / 59.5` (**1.70×**) |
| **Larval *Drosophila* `early` (`>= 3`, `k0=3`)** | 33 motifs (`step=1`), 18 (`step=2`) | **0 at `k=3`** (`LN ⇄ LN` reciprocity explains `k=3`); **9 at `k0=4..6`** (`1` family, `d_min=2..3`) | `35 / 11.2` (**3.12×**) |
| **Larval *Drosophila* `early` (`>= 1`, `step=1`)** | — | **13 pure motifs (`k=3..6`, 2 families; ALL `d_min >= 2`)** | `125 / 42.0` (**2.97×**) |
| **Larval *Drosophila* `higher` (`>= 5`)** | 0 motifs | **0 motifs** | `5 / 8.8` (`0.57×`) |
| ***C. elegans* (`>= 3`, `step=1`/`2`)** | 33 motifs (`k=3..16`, `k=5..11` hitchhikers) | **3 pure motifs (`k=3..4`, 2 families; ALL `d_min = 2`, 0 dangling leaves)** | `29 / 8.1` (**3.60×**) |
| ***C. elegans* (`>= 1`, `step=1`)** | 129 motifs (`k=3..5`, 67–81% hitchhikers) | **4 pure motifs (`k=3..4`, 2 families; ALL `d_min = 2`)** | `233 / 71.6` (**3.26×**) |
| ***C. elegans* (`>= 1`, `step=2`)** | *(infeasible with hitchhikers)* | **11 pure motifs (`k=3..6`, 2 families; 7 new `k=5..6` via 2-node jumps)** | `233 / 71.6` (**3.26×**) |
| **24 matched trained RNNs (12 fly + 12 worm)** | 23/24 zero; `worm_rnn8102` (`>=1`): 220 dangling trees | **23 / 24 zero (`worm_rnn8102` -> 0!)**; 1 / 24 (`worm_rnn8106_e745`) had 1 borderline `k=3` (`p=0.04`), **0 / 24 at `k >= 4`** | `0.64×–1.57×` (no biological-scale reciprocity) |

> **Zero hard-coded degree filters were used:** across `fly_whole` (`step=1`), `fly_early` (`>=1`), `worm >= 3`, and `worm >= 1` (`step=1`), **100% (26 / 26)** of surviving motifs automatically satisfied `min_undir_deg >= 2` purely from the reciprocal null and parent-anchored vertical shard statistic.

---

## 2. Headline Shadow-Free Biological Discoveries

### A. Larval *Drosophila* Whole Brain (`>= 5` synapses, 2,952 neurons, 18 cell types)
1. **3-layer stacked double bi-fan + FFL (`k = 6` peak, `max_step = 2` only, `obs = 7 / 0.19`, `37×`, `z_v = 4.57`, `p = 0.010`, 9 edges, `d_min = 2`):**
   - `E=sensory, F=sensory -> {C=PN, D=PN} -> {A=LHN, B=LHN}` with internal `B(LHN) -> A(LHN)` FFL.
   - **Independently bilaterally replicated:** `L-only = 30`, `R-only = 39`, `Cross = 15` across **52 distinct neurons**. Invisible to `max_step = 1` because adding a single sensory neuron at `k = 5` leaves the upper `2×2` bi-fan open.
2. **4-area innate + learned coincidence integrator with closed premotor loop (`k = 5` peak, `step = 1`, `obs = 4 / 0.00`, `z_v = 4.00`, `p = 0.010`, 7 edges, `d_min = 2`):**
   - `D=PN -> {A=LHN, B=LHN}`, `C=MBON -> {A=LHN, B=LHN}`, and closed premotor collateral `B(LHN) -> E(pre-DN-VNC) -> A(LHN)` alongside `B -> A`.
   - **100% ipsilateral and bilaterally replicated:** `L-only = 7`, `R-only = 5`, `Cross = 0` across **25 distinct neurons**.
   - Grew directly from the `k = 4` **shoulder** `MBON + PN -> (LHN -> LHN)` (`obs = 6 / 0.78`, `z_v = 3.24`, `L = 15, R = 10, X = 0`, 38 neurons) — previously buried under 23 dangling-leaf hitchhikers in `v0.1.5`.
3. **4-LHN convergent innate-to-premotor bi-fan (`k = 6` peak, `max_step = 2`, `obs = 7 / 0.03`, `233×`, `z_v = 5.30`, `p = 0.010`, 8 edges, `d_min = 2`):**
   - `E=PN -> {A, B, D=LHN}`, `B->A`, and `{C=LHN, D=LHN} -> {A=LHN, F=pre-DN-VNC}` (`L = 1, R = 2, Cross = 14`, 39 neurons — predominantly bilateral/commissural premotor integration).
4. **Co-projection `PN -> LHN` + `LN` feedback (`k = 5` peak, `obs = 8 / 0.35`, `z_v = 4.07`, 7 edges, `d_min = 2`):**
   - `{D=PN, E=PN} -> {A=LHN, B=LHN, C=LN}` with `B -> A` (`L = 6, R = 9, X = 2`, 46 neurons).

### B. Larval *Drosophila* Early Circuit (`LN / PN / PN-somato`)
- **`fly_early >= 3`, `k0 = 3` vs. `k0 = 4`:** Under the reciprocal null, `k = 3` yields **0** motifs (showing that `fly_early`'s `k = 3` enrichment at `>= 3` synapses is fully explained by its `3.12×` `LN ⇄ LN` pairwise reciprocity). Starting at `k0 = 4` reveals **9 independent `k = 4..6` higher-order motifs**, crowned by a **complete 3-layer `LN -> {3 PN} -> {2 LN}` closed feedback/normalization loop** (`k = 6` peak, `obs = 12 / 0.31`, `39×`, `z_v = 7.33`, `d_min = 3`, 9 edges, `L = 8, R = 112, X = 12`, 54 neurons).
- **`fly_early >= 1` (`step = 1`):** Recovers **13 pure closed circuits (`k = 3..6`, ALL `d_min >= 2`)**, including the complete 6-edge `LN ⇄ LN ⇄ LN` mutual triad (`19 / 2.87`, `L = 4, R = 4, X = 0`), a `PN -> PN -> PN` FFL (`5 / 0.95`, `L = 3, R = 3, X = 0`, separate physical family!), and dense 12–14-edge 5–6-LN inhibitory cliques (`7 / 0.00`, `z_v = 7.00`, `d_min = 3`).

### C. *C. elegans* Whole Connectome (`279` neurons, 7 classes)
- **`worm >= 3` (`step = 1` & `step = 2`):** Collapses 33 noisy motifs (`k = 3..16`) down to **3 exact independent circuits** (`2` physical families, all `d_min = 2`):
  - `S -> S -> I` sensory FFL (`11 / 3.87`) extending to **`{2 S} -> (S -> I)`** 4-neuron convergent sensory FFL (`4 / 0.07`, `z_v = 3.47`, 5 edges)
  - `(M ⇄ M) -> M` convergent reciprocal motor triad (`4 / 0.67`, 4 edges).
- **`worm >= 1` (`step = 1` & `step = 2`):**
  - `step = 1`: **4 pure closed circuits** — `(S ⇄ S) -> I` (`27 / 12.05`), `(I ⇄ I) -> I` (`32 / 18.31`), `(M ⇄ M) -> M` (`16 / 5.74`), and a `k = 4` **shoulder** `{S ⇄ S ⇄ S} -> I` complete 3-sensory mutual clique converging on an interneuron (`5 / 0.12`, `z_v = 3.91`, 8 edges, `42×` enriched even after preserving all `S ⇄ S` reciprocity!).
  - `step = 2`: bridges `k = 3 -> k = 5` to discover **6 independent 5-neuron circuits + 1 6-neuron circuit**, led by a **5-interneuron hourglass/bowtie rich-club relay** (`k = 5` peak, `obs = 15 / 1.73`, `z_v = 5.46`, `d_min = 2`, 8 edges: `C(I) -> (D(I) ⇄ E(I)) -> {A(I), B(I)}`).

---

## 3. Verification: Biological Connectomes vs. 24 Matched Trained RNNs
Once pairwise reciprocity (`k = 2`) and vertical hitchhiking are controlled:
- **Biology:** Strong `k = 2` reciprocity (`1.7×–3.6×` in early/whole circuits; `0.57×` in associative mushroom body) **plus** genuinely independent, bilaterally replicated, closed `k = 3..6` multi-area microcircuits (`z_v = 3.2–7.3`, `d_min = 2–3`).
- **Trained RNNs (24 runs across fly & worm):** **23 / 24 = 0 motifs** (including `worm_rnn8102` dropping from `220 -> 0`!) and **0 / 24 at `k >= 4`** (`1 / 24` borderline `k = 3` at `p = 0.04`, matching the calibrated `alpha = 0.05` null rate).

---

## 4. Stress-Testing Against Anatomical Compartments, Bilateral Homology & Structured RNNs

### A. Three-Tier Null Hierarchy & Exact Bilateral Homology on Larval *Drosophila* (`>= 5` synapses)
Using Winding et al. (2023) `annotations.csv` (`left_id`/`right_id` bilateral homologous pairs and 93 fine-grained `level_7_cluster` anatomical compartments; reproducible script [validate_fly_null_hierarchy.py](validate_fly_null_hierarchy.py), JSON [fly_null_hierarchy.json](fly_null_hierarchy.json)):

| Headline Motif | Obs MNI | Type-pair Recip Exp | +Hemisphere Recip Exp (`p`) | +93 `level_7_cluster` + Hemi Recip Exp (`p`) | Exact L==R Homologous Circuits |
|---|---:|---:|---:|---:|---:|
| `k=3` `PN -> (LHN -> LHN)` | 37 | 23.93 | 29.49 (`0.020`) | **35.05 (`0.320`, n.s.)** | — |
| `k=4` `{2 PN} -> (LHN -> LHN)` | 16 | 3.50 | 6.11 (`0.010`) | 11.37 (`0.050`) | 4 (of L=17, R=13) |
| **`k=4` shoulder `MBON + PN -> (LHN -> LHN)`** | **6** | 0.78 | **1.73 (`0.010`)** | **2.73 (`0.010`)** | **9 / 10 R (90%, 17/18 neurons)** |
| **`k=5` `{2 PN} -> (LHN -> LHN) + LN`** | **8** | 0.35 | **0.76 (`0.010`)** | **3.06 (`0.010`)** | 2 (of L=6, R=9) |
| **`k=5` `PN + MBON -> (LHN -> pre-DN-VNC -> LHN)`** | **4** | 0.00 | **0.06 (`0.010`)** | **0.18 (`0.010`, 22×)** | **5 / 5 R (100%, 12/12 neurons)** |
| **`k=6` `{2 sensory} -> {2 PN} -> {2 LHN} + FFL`** | **7** | 0.19 | **0.45 (`0.010`)** | **1.77 (`0.020`, 4×)** | **6 exact 6-neuron pairs (4 modalities, 14 clusters)** |
| **`k=6` `4-LHN + PN -> pre-DN-VNC` bi-fan** | **7** | 0.03 | **0.13 (`0.010`)** | **0.77 (`0.010`, 9×)** | 0 (14/17 cross-hemisphere) |

- **Key biological identity result:** The `k = 5` closed coincidence-to-premotor loop (`PN + MBON -> (LHN -> pre-DN-VNC -> LHN)`) consists of exact named bilateral homologs including multimodal `mPN iACT B2` / `Multiglomerular PN 7`, `MBON-b1`/`b2`/`c1`, convergence neurons **`CN-26 -> CN-27`**, and `pre-DN-VNC` (`5675990` L ↔ `15688523` R). The `k = 6` stacked double bi-fan+FFL recurs across **four independent sensory modalities** (olfactory, visual, gustatory, thermo-warm) and **14 `level_7_cluster`s**, refuting single-glomerulus or simple spatial-proximity explanations.
- **Sharp methodological lesson:** Simple `k = 3` triangles are fully explained by the 93 anatomical clusters (`p = 0.32`), proving that genuine sub-cluster synaptic wiring rules live at **`k = 4–6`**.

### B. Structured RNN Controls (L1 Sparsity, Dale's Law, Spatial Wiring Cost; `N = 279`)
| RNN Variant (`load_digits`, 20 epochs) | Test Acc | Mutual Pairs (`e = 745` / `2194`) | Independent `k >= 3` Motifs (`v0.1.6`) |
|---|---:|---:|---|
| L1 sparsity (`3e-4`) | 97.6% | 7 / 36 | **0** / **0** |
| Balanced Dale's law (50/50 E/I) | 97.8% | 3 / 31 | **0** / **0** |
| 2D spatial distance wiring cost | 98.2% | 12 / **84** | **0** / **0** |
| 2D spatial wiring cost + Dale's law | 96.7% | 17 / **92** | **0** / **0** |

Spatial wiring cost + Dale's law triples `k = 2` reciprocity (`31 -> 92` mutual pairs, moving partway toward *C. elegans*'s `233`), yet **0 / 8 structured RNN runs** produce any independent `k >= 3` microcircuit once `k = 2` reciprocity is controlled.

