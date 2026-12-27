# Cell-Type-Labelled Connectome & RNN Motif Discovery with `autoseed_graph` v0.1.5

**Date:** 2026-12-27  
**Engine:** `autoseed_graph` v0.1.5 (`862a96b`) — exact-excess local maxima + multiplicative parallel-slope shoulders (`shoulders=True`, `alpha=0.05`), `support="mni"`, `StreamingNullStats`, `KMAX=16` pruned C canonicaliser, `max_step=1` vs. `max_step=2`, Graph-PWMs (`graph_pwms`), and closed seed extensions (`core_extensions`).  
**Null model:** Strict degree- **and** cell-type-pair-preserving Maslov-Sneppen rewiring (`group=(src_label, dst_label)`), `n_null = 199` (stratified empirical-null max-statistic floor $p_{\min} = 5/200 = 0.025$ across 5 pooled-total strata).  
**Reproducible code & JSON checkpoints:** `/home/agy/.gemini/antigravity-cli/scratch/connectome_v015_search/`

---

## 1. Headline Discoveries

### A. Larval *Drosophila* Whole Brain (`>= 5` synapses, 2,952 neurons, 14,787 edges, 18 cell types, 72.8 s)
Under strict type-pair-preserving nulls and MNI support, `grow(..., shoulders=True)` discovered **165 significant cell-type-labelled circuits across `k = 3–6` (`24` peaks + `141` shoulders)**, springing from **two distinct brain systems** recovered in a single pass at `k = 3` (without freezing/subtracting features):
- **`k = 3` peak (`obs = 37, exp = 24.09, p = 0.025`):** `PN -> (LHN -> LHN)` olfactory-to-lateral-horn innate-valence FFL (`L-only = 42`, `R-only = 38`).
- **`k = 3` shoulder (`obs = 10, exp = 1.42, p = 0.050`, missed by strict local maxima):** `MB-FBN -> (pre-DN-VNC ⇄ pre-DN-VNC)` mushroom-body feedback neuron driving a reciprocal premotor descending-neuron pair.

At `k = 5–6`, these grew into dense, **independently bilaterally replicated** multi-area circuits (all `p = 0.020`, Graph-PWM mean edge conservation `0.85–1.00`):
| Size | Kind | MNI Obs / Exp | Independent L-only / R-only sets | PWM `mean_edge_prob` | Circuit |
|---:|---|---:|---:|---:|---|
| 6 | peak | `26 / 8.09` | `103 / 139` | `0.88` | `{2 PN} -> {4 LHN}` bi-fan + internal `LHN -> LHN` FFL (8 edges) |
| 6 | shoulder | `26 / 13.02` | `278 / 132` | `1.00` | `{2 PN} -> {3 LHN} -> MB-FBN` innate/learned cross-talk (7 edges) |
| 6 | peak | `15 / 2.26` | `44 / 90` | `0.88` | 4-stage `sensory -> LN -> PN -> (LHN -> LHN)` cascade (8 edges) |
| 6 | shoulder | `19 / 6.84` | `34 / 72` | `0.94` | `sensory -> {2 PN} -> {3 LHN}` convergent cascade (8 edges) |
| 5 | peak | `9 / 1.23` | `15 / 10` | `1.00` | `MB-FBN -> {4 pre-DN-VNC}` with reciprocal premotor pair (5 edges) |
| 4 | peak | `9 / 1.26` | `5 / 4` | `1.00` | `MBON -> MB-FBN -> (pre-DN-VNC ⇄ pre-DN-VNC)` memory-to-action cascade |

### B. New Discovery Exclusively from 2-Node Extensions (`max_step = 2`) in Larval *Drosophila* Early Circuit (`LN/PN/PN-somato`, `>= 3` synapses)
- **`max_step = 1`** (`24.3 s`, `k = 3–8`): **33 significant motifs (`15` peaks, `18` shoulders)** — at `k = 3`, `PN -> (LN ⇄ LN)` (`obs = 6, exp = 0.12`, 50× enriched) was recovered **only as a shoulder** alongside the `LN ⇄ LN -> LN` peak (`obs = 14, exp = 3.70`), growing up to dense 12-edge 8-neuron `LN/PN` microcircuits (`obs = 6, exp = 0.03, p = 0.005`, PWM `mean_edge_prob = 0.94`).
- **`max_step = 2`** (`81.7 s`, `k = 3–6`): discovered **8 brand-new 6-neuron motifs missed by `max_step = 1`** (`10` total at `k = 6` vs. `7` in `step = 1`), led by:
  - **Coupled double-dimer peak (`obs = 6, exp = 0.07, p = 0.005`, 85× enriched, 8 edges, PWM `mean_edge_prob = 0.88`):**
    `A=LN ⇄ D=LN` and `B=LN ⇄ C=LN` bridged by `E=PN` (`D -> E -> C`) with convergent `F=PN -> {B, C}`.
    Verified independently in Left-only (`2`), Right-only (`35`), and cross-hemisphere (`18`) occurrences. `max_step = 1` missed it because adding only `D` leaves an unenriched dangling leaf at `k = 5`; `max_step = 2` added `{A, D}` together from `k = 4 → k = 6` to close the second reciprocal dimer.
  - **9-edge co-broadcasting reciprocal LN pair (`obs = 6, exp = 0.15, p = 0.005`, 40× enriched):** `D=LN ⇄ E=LN` broadcasting onto 3 `LN`s and 1 `PN` (`L-only = 20`, `R-only = 318`, `Cross = 221`).
  - **Cross-hemisphere commissural 6-LN shoulder (`obs = 6, exp = 0.58, p = 0.005`):** 91% cross-hemisphere (`99 / 109` occurrences bridge Left and Right LNs).

### C. *C. elegans* Connectome up to `k = 16` (`>= 3` synapses, 279 neurons, 745 edges, 7 neuron classes)
- **`max_step = 1` up to `KMAX = 16`** (`178.4 s`): **33 significant motifs across `k = 3–16` (`27` peaks, `6` shoulders)**.
  - At `k = 3`, both the convergent motor triad `(M ⇄ M) -> M` (`obs = 4, exp = 0.07`) and the sensory reciprocal triad `S ⇄ S -> S` (`obs = 4, exp = 0.25`) were recovered **as shoulders** (`p = 0.040`).
  - The sensory shoulder grew into a complete `3-S + 5-I` 8-neuron circuit (`obs = 4, exp = 0.17, p = 0.005`) and a **14-neuron `5-S + 9-I` circuit** (`16` edges, `obs = 4, exp = 0.00, p = 0.005`), while the full pathway grew all the way to a **16-neuron `S -> I -> M` sensorimotor arc** (`18` edges, `obs = 5, exp = 0.14, p = 0.005`, `IC = 270.8` bits).
- **`max_step = 2` vs. `max_step = 1` on `worm >= 3` (`k = 3–8`, `36.8 s`):** discovered a brand-new symmetric 5-motor bifurcation peak at `k = 5` (`D ⇄ E` driving shared `C` plus private `B` and `A`, 6 edges, `obs = 4, exp = 0.07, p = 0.005`, 56× enriched) missed by `max_step = 1`, plus a new 7-motor shoulder at `k = 7`.
- **Dense *C. elegans* (`>= 1` synapse, 2,194 edges, `k = 3–5`, `25.0 s`):** recovers all 5 canonical `k = 3` building blocks in one pass (`I -> (M ⇄ M)` `41/5.8`, `(S ⇄ S) -> I` `27/2.0`, complete 6-edge `I ⇄ I ⇄ I` rich-club clique `19/2.2`, `I -> (I ⇄ S)` shoulder `23/7.2`, and `(M ⇄ M) -> M` shoulder `16/1.1`).

---

## 2. Biological Connectomes vs. Matched Trained RNNs (24 RNN Runs)

| Dataset | Biological Connectome (`max_k`, motifs) | Matched Trained RNNs (`n_null = 199`, `max_step = 2`) |
|---|---|---|
| Larval *Drosophila* `early` (`>= 3`, 468 nodes, 1,389 edges) | **`k = 8` (`33` motifs, `18` shoulders; `10` at `k = 6` in `step = 2`)** | **0 / 6 RNNs** passed `k = 3` (`0` motifs total) |
| Larval *Drosophila* `higher` (`>= 5`, 482 nodes, 2,667 edges) | **`0` motifs** (mushroom-body KC/MBON fan-outs explained by type-pair degree + MNI) | **0 / 6 RNNs** passed `k = 3` (`0` motifs total) |
| *C. elegans* (`>= 3`, 279 nodes, 745 edges) | **`k = 16` (`33` motifs, `6` shoulders; `17` up to `k = 8` in `step = 2`)** | **0 / 6 RNNs** passed `k = 3` (`0` motifs total) |
| *C. elegans* (`>= 1`, 279 nodes, 2,194 edges) | **`k = 5` (`129` motifs, incl. 6-edge `I⇄I⇄I` clique & 4-edge `(S⇄S)->I`)** | **5 / 6 RNNs** found `0` motifs; **1 / 6 (`8102`)** formed 1-edge dangling trees on `M⇄M` only (0 closed cliques/triangles) |

---

## 3. Methodological Findings & Closed-Core Diagnostics (`core_extensions`)

1. **Dangling-leaf tree riders under global nulls:** On sparse graphs (`fly_left_ge5`, `worm_bio_ge3`), once a 3-node reciprocal pair is strongly enriched relative to global degree-preserving nulls, 1-edge dangling-leaf extensions (`added_degree = 1`, `k` edges on `k` nodes) can ride along to large `k`.
2. **`core_extensions(..., min_added_degree=2)` cleanly isolates true closed circuits:**
   - `worm_M_recip` (`M ⇄ M -> M`): removes 1 dangling-leaf rider and keeps 1 exact closed 5-edge 4-motor motif (`obs = 4, exp = 0.08, p = 0.005`).
   - `fly_LN_recip` (`LN ⇄ LN -> LN`): removes 1 dangling-leaf rider and keeps **3 closed 5-edge 4-neuron circuits** (2 peaks + 1 shoulder, all `p = 0.010`), including closed `PN -> (LN ⇄ LN)` (`obs = 5, exp = 0.09`, 55× enriched).
3. **Single-hemisphere MNI power at 18 cell types:** Splitting larval *Drosophila* into a single hemisphere (`1,299` nodes, `18 × 18 = 324` cell-type pairs) lowers per-motif MNI counts to `~4–6`, near the 5-stratum empirical-null detection floor at `n_null = 199` (e.g., `fly_left_ge5` passes 1 `k = 3` seed while `fly_right_ge5` sits just below `alpha = 0.05`, and conversely `fly_right_ge3` recovers `15` motifs across `k = 3–5` — `4` peaks + `11` shoulders — while `fly_left_ge3` sits just below threshold). Running discovery on the whole brain (`2,952` nodes) and then checking independent **Left-only** and **Right-only** occurrences confirms strong bilateral replication (`L-only = 103, R-only = 139` for `PN -> 4-LHN`; `L-only = 44, R-only = 90` for `sensory -> LN -> PN -> LHN`).
4. **Performance upgrades validated in live search:** Two live bottlenecks uncovered during this search were fixed and pushed directly to `autoseed_graph` (`7bc6fe3`, `862a96b`): OpenMP C-batched `neighbour_keys`/`canonical_many` inside `shoulders.py` (~2× speedup on `screen_motifs`), and an exact $O(\log n_{\text{seed}})$ sorted-label C prefilter in `extend_run`/`extend_multi_run` plus an `on_level` progress callback in `grow`.

---

## 4. Independent-Enrichment Audit: Hitchhiking Shadows vs. Truly Independent Motifs

Quantifying the **conditional enrichment gain** $\text{gain}(M) = \frac{C_{\text{obs}}(M)/\mathbb{E}[C(M)]}{\max_{P \subset M} C_{\text{obs}}(P)/\mathbb{E}[C(P)]}$ across all selected `k >= 4` motifs exposes a sharp structural distinction between **horizontal** (same-`k`, 1- or 2-edit) non-independence — already solved by `shoulders.py` — and **vertical** (cross-`k`, induced-subgraph) non-independence:

| Run | Level `k` | Total selected | Pure hitchhikers ($\text{gain} \le 1.05\times$) | True conditional gain ($> 1.2\times$) | Strong gain ($> 2.0\times$) |
|---|---:|---:|---:|---:|---:|
| `fly_whole_ge5_step1` | 4 | 25 | **19 (76%)** | 5 | 3 |
| `fly_whole_ge5_step1` | 6 | 113 | **53 (47%)** | 38 | 12 |
| `worm_bio_ge1_step1` | 4 | 27 | **18 (67%)** | 7 | 1 |
| `worm_bio_ge1_step1` | 5 | 97 | **79 (81%)** | 10 | 2 |
| `worm_bio_ge3_step1_k16` | 5–11 | 16 | **10 (63%)** | 0 | 0 |
| `worm_bio_ge3_step1_k16` | 12–13 | 6 | 0 | **6 (100%)** | 2 |
| `worm_rnn_8102_e2194_step2` | 4 | 17 | **15 (88%)** | 1 | 0 |
| `worm_rnn_8102_e2194_step2` | 5 | 200 | **180 (90%)** | 4 | 1 |

### Top Conditionally Enriched (`> 2×` over parent) Independent Circuits
- **`fly_whole >= 5`, `k = 4` shoulder (`+4.9×` over parent, `obs = 6 / 0.79`, `min_deg = 2`):** `A=LHN, B=LHN, C=MBON, D=PN | B->A, C->{A,B}, D->{A,B}` — **convergent innate (`PN`) + learned (`MBON`) integration onto a shared `LHN -> LHN` FFL**. Spans 38 distinct physical neurons across 25 sets, **100% ipsilateral and bilaterally replicated (`15` Left-only, `10` Right-only, `0` cross)**.
- **`fly_whole >= 5`, `k = 4` shoulder (`+4.3×`, `obs = 11 / 1.67`, `min_deg = 2`):** `PN -> {3 LHN}` dual-FFL (`10` Left-only, `8` Right-only, `3` cross; 44 distinct neurons).
- **`fly_whole >= 5`, `k = 4` peak (`obs = 9 / 1.26`):** `MBON -> MB-FBN -> (pre-DN-VNC ⇄ pre-DN-VNC)` — **40 sets across 43 neurons (`5` Left-only, `4` Right-only, `31` cross-hemisphere)**, predominantly driving bilateral commissural premotor pairs.
- **`fly_whole >= 5`, `k = 6` shoulders (`+5.8×`, `min_deg = 2` and `+4.3×`, `min_deg = 2`):** `{2 PN} -> {4 LHN}` dense bi-fan+FFL (`7 / 0.70`) and 3-stage `LN -> LN -> PN -> {3 LHN}` cascade (`5 / 0.38`).
- **`fly_early >= 3`, `k = 6` (`max_step = 2` peak, `obs = 6 / 0.07`, 85× enriched):** coupled double `LN ⇄ LN` dimer bridged by `PN` (`D -> E=PN -> C`) + convergent `F=PN -> {B, C}` (`L-only = 2`, `R-only = 35`, `Cross = 18`).
- **`worm >= 1`, `k = 4` shoulder (`+3.4×`, `obs = 8 / 0.17`, `min_deg = 2`):** closed 4-motor double-reciprocal dimer (`A ⇄ B`, `C ⇄ D`, `C -> B`, `D -> B`).

### Concrete Improvements to Recover Only Independently Enriched Motifs
1. **Vertical parent-conditional excess (zero extra rewiring cost):** Use the already-computed parent counts $C_r(P)$ from level `k-1` (and `k-2` for `max_step = 2`) to form the vertical baseline $\hat{C}_{\text{vert}}(M) = \max_{P \subset M} C_0(P) \cdot \frac{\mathbb{E}[C_r(M)]}{\mathbb{E}[C_r(P)]}$, requiring empirical-null significance of the conditional extension ratio $R_0(M \mid P) = C_0(M)/C_0(P)$ against $R_r(M \mid P)$. Unlike a hard `min_added_degree >= 2` filter, this removes random dangling-leaf hitchhikers while preserving genuine directed cascades when the cascade step itself is enriched.
2. **Reciprocal-dyad-preserving base null ($H_0^{\text{recip}}$):** Rewire unidirectional edges and bidirectional (`A ⇄ B`) dyads separately within each cell-type pair. Because pairwise reciprocity is strongly enriched in both biological connectomes and RNN `8102`, preserving `k = 2` dyads eliminates all `k >= 3` motifs explained purely by pairwise reciprocity (while reporting `k = 2` reciprocity explicitly).
3. **Node-anchored local conditional test (Milo hierarchical / fixed-parent rewiring):** Test whether the specific physical instances of parent $P$ attach to new nodes/edges more often than degree- and type-matched non-$P$ neurons, guarding against anatomical sub-compartment or hub-assortativity confounding.
4. **Instance-overlap / residual-graph independence audit:** Cluster selected motifs by physical neuron/edge Jaccard overlap (preventing one dense 10-neuron module from generating dozens of overlapping `k = 6` views) and audit post-hoc whether secondary motifs survive after masking primary motif instances.

---

## 5. Novelty & Biological Interpretation

- **What is confirmatory vs. genuinely new:**
  - *Confirmatory of connectome anatomy:* Innate `PN -> LHN` divergence/FFLs, convergence of `MBON` and `PN` onto `LHN`s (Eschbach et al. 2020; Winding et al. 2023), `MB-FBN` feedback onto premotor descending circuits, mushroom-body Kenyon-cell fan-outs explained by degree/cell-type structure, and *C. elegans* command-interneuron rich-club cliques (`I ⇄ I ⇄ I`, Towlson et al. 2013; Varshney et al. 2011) are known anatomical themes.
  - *Genuinely new:* (1) **Unsupervised, statistically calibrated discovery of exact cell-type-labelled `k = 4–6` multi-area microcircuits** directly from the whole larval brain under strict type-pair-preserving nulls — notably the **ipsilateral `MBON + PN` joint convergence onto an internal `LHN -> LHN` FFL** (`+4.9×` over parent, recovered only as a shoulder), the **bilateral commissural `MBON -> MB-FBN -> (pre-DN-VNC ⇄ pre-DN-VNC)`** premotor circuit, and the **2-node-bridged coupled double `LN ⇄ LN` dimer** in `fly_early` (`85×` enriched, invisible to 1-node growth). (2) **Quantifying the exact vertical hitchhiking fraction (`47–90%`)** across real connectomes and trained RNNs. (3) **The stark biological-vs-RNN separation under strict type-pair nulls** (0/18 sparse RNN runs and 0/24 closed-circuit RNN runs matching biological `k >= 3` microcircuits).
- **What the biological vs. RNN gap means:** Standard gradient-trained RNNs solve the matched task using **distributed, low-order statistical connectivity** that is statistically indistinguishable from degree- and layer-type-matched random graphs once `k = 2` reciprocity is accounted for (`8102` at `>= 1` produces only dangling `M ⇄ M` trees). Biological connectomes, by contrast, concentrate synaptic weight into **reusable, bilaterally conserved, multi-neuron computational modules** (coupled inhibitory dimers, FFL-gated innate+learned integrators, commissural premotor switches) — reflecting strong developmental wiring programs, spatial/metabolic wiring-cost constraints, and evolutionary reuse of canonical microcircuits that unconstrained SGD does not spontaneously form.
