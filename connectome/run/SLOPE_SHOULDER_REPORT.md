# Multiplicative Parallel-Slope Shoulder Detection and Recursive Graph Motif Discovery in Biological Connectomes vs Matched Trained ANNs

**Date:** 27 December 2026  
**Branch:** `connectome-extension` (continuing from commit `1ebd0daceb5e651e4fb63b0510cc678db96e0112`)

---

## 1. Audit of the Experimental Slope Screen (`1ebd0da`)

Before running expensive connectome computations, we mathematically and empirically audited `connectome/run/slope_search.py` at commit `1ebd0da`. Six critical flaws were identified and verified in controlled simulations:

1. **Catastrophic `+d` false-positive explosion on peaks and fuzzy skirts.**  
   Commit `1ebd0da` scored four-point edge-edit squares `(a, b, c, d)` using the additive contrast `t = a - b - c + d`, gated only by `(a > 0) & ((b > a) | (c > a))`, and took the maximum over squares. For any decaying peak at `d` (including a sharp delta spike with `d = 300,000` and pure noise `b = 2, a = 1, c = 0`, or any product-form fuzzy peak $f(x, y) = M\alpha^x\beta^y$ where $a - b - c + d = M(1-\alpha)(1-\beta) > 0$), the `+d` term inflates `t` to $+M$ even when `a` is pure noise. In 100-replicate benchmarks, `orig_slope` triggered **65% FWER** under `common_only` (dominant peak only), **90–94% FWER** with planted rare motifs, and **100% FWER** on fuzzy dominant peaks.
2. **Blindness to genuine 1-edit shoulders.**  
   When the dominant peak sits at `b` (`300,000`) and a genuine rare motif sits 1 edge-edit away at `a` (`30`), off-peak corners `(c, d)` are near zero, driving `t = a - b - c + d ≈ -300,000 < 0`. `orig_slope` achieved **0/100** recovery on `sharp_1edit_rare` and **0/100** on `fuzzy_01_plus_1edit_rare`.
3. **Severe rare-feature suppression by `limit=128`.**  
   Restricting candidates to the top 128 keys by pooled total count (`totals`) systematically discards rare motifs. On real whole-connectome 4-clique root screens (`D = 499`), **15/15 (100%)** passing raw-excess keys in *C. elegans* and **35/38 (92.1%)** in *Drosophila* lie **outside rank 128**. At deeper *Drosophila* screens, genuine passing slope shoulders occurred at pooled ranks **132, 150, 181, 208, 211, 218, 246, 278, 1,646, and 5,528–8,284**—all suppressed by `limit=128`.
4. **Unstratified pooled max-statistic.**  
   Taking a single global maximum across all raw contrasts allowed high-count, high-variance motifs to drown rare low-count shoulders in the null distribution.
5. **Geometric omissions in `square()`.**  
   Requiring `all(q)` without calling `local_extension.exchange()` dropped valid connected 2-node extensions where node 1 loses direct parent edges while remaining connected via node 2. Requiring `len(set(q)) == 4` discarded symmetry-equivalent 3-point collinear paths (`b == c`, such as `(1, 1) -> (1, 3) -> (1, 7)` and the 8-node *Drosophila* shoulder `(1472, 2944)`).
6. **Implementation & scaling bottlenecks.**  
   `slope_search.py` crashed when `observed_counts=None`, linearly re-scanned `scores.tsv` per candidate, doubled peak `p`-values unconditionally, and ran pure-Python streaming loops that took >6 minutes on 41.7M-row cached null screens.

---

## 2. Corrected Multiplicative Parallel-Slope Shoulder Detector

We replaced `slope_search.py` with a principled, exact, local-search shoulder detector that retains the exact C ownership-counting engine (`owner_counts.c`), reuses compatible `.npz` randomisation caches, avoids constructing the full motif-space graph, and removes `limit=128` completely:

- **Exact absolute excess local maxima (no enrichment ratios):**  
  Local maxima are defined at fixed extension size (comparing size $n+1$ with $n+1$, and $n+2$ with $n+2$, matching AutoSeed) on exact integer background-corrected excess numerators $Z(k) = D \cdot O(k) - \sum_{r=1}^D N_r(k)$ over 1-directed-edge-edit neighbours (including valid `exchange` connectivity).
- **Non-negative bounded residual (`0 <= R(a) <= E(a)_+`):**  
  For each observed positive-excess non-peak signature $a$, we predict a non-negative local skirt $\hat{E}_{\text{slope}}(a) \ge 0$ along parallel edge-edit squares without subtracting any previously discovered global features, and score the residual $R(a) = \max(0, E(a) - \hat{E}_{\text{slope}}(a))$. Because $R(a) \le E(a)_+$ everywhere, a giant peak at $d$ can never inflate $R(a)$ above $a$'s own excess.
  1. **2-edit uphill squares** ($d > \max(b, c)$ and $b, c > 0$, including symmetric $b = c$): predicts $\hat{E}_{\text{2-edit}} = E(b)E(c)/E(d)$. By the identity $\frac{bc}{d} - (b + c - d) = \frac{(d-b)(d-c)}{d} > 0$, this is exact for product-form / independent-edge fuzzy skirts and automatically conservative on linear additive ramps.
  2. **1-edit uphill peak flanks (Orbit-Stabilizer conservation + LOO guard):** For each strictly uphill peak $b$, orthogonal parallel steps $(b \to d, a \to c)$ are grouped by **unique canonical $d$** so parent automorphisms that split $c$ into multiple canonical classes never double-count $d$. Signed excess $\sum_{c \in \text{orbit}(d)} E(c)$ is summed to eliminate rectification bias on noise. Genuine flanks require $0 < Z(d) < Z(b)$ and $Z(d) > 4\sigma_d$ (permutation-invariant pooled RMS). When $\ge 3$ flanks exist, a leave-one-out check dropping the lowest-$c/d$ flank prevents an independent motif at a sibling flank from depressing $\hat{\rho}$ and triggering sibling false positives.
- **Quasi-Poisson 2×2 $G$-test for overdispersed skirts:**  
  Real connectome embeddings overlap heavily in hub neurons, producing strong empirical null overdispersion (median $\phi = \text{Var}/\text{Mean} = 3.40$ in whole worm, $8.95$ in whole fly, p90 = $232$). When a skirt model exists, Poisson $G$-testing suffers 71% FWER on clustered fuzzy peaks. We compute a permutation-invariant leave-max-out empirical overdispersion estimate $\hat{\phi}_{\text{trim}}(a) \ge 1$ in a single vectorized pass and require the overdispersion-scaled one-sided 2×2 $G$-statistic $G / \hat{\phi}_{\text{trim}}(a)$ to pass Bonferroni correction over all candidates having a skirt model.
- **Unified stratified empirical null calibration & vectorized aggregation:**  
  Because $0 \le R_r(a) \le Z_{r,a}$, calibrating both fixed-size peaks $Z_0(k)$ and slope residuals $R_0(k)\cdot D$ against the single stratified excess max-statistic $M_{g, 0 \dots D} = \max_{k \in g} Z_{r,k}$ controls FWER $\le \alpha$ under both global and `common_only` composite nulls without a 2× Bonferroni penalty. Vectorized NumPy `argsort` + `reduceat` + `maximum.at` aggregates 41.7M cached null records (947,719 unique signatures) in **12.8s** (30× speedup), eliminating any need for `limit=128`.

---

## 3. Validation Benchmark Results (`slope_benchmark.json`)

Reproduce via:
```bash
cd connectome/run
python3 -m unittest test_slope_search test_excess_score test_graph_autoseed test_multi_shoulder test_owner test_owner_search test_overnight -v
OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 nohup python3 -u bench_slope_methods.py --reps 100 --draws 199 --null-trials 40 --limit-draws 499 --output slope_benchmark.json > slope_benchmark.log 2>&1 < /dev/null &
```
All 27 unit and regression tests pass in 4.2s.

### Part A — Asymmetric 4D Edge-Edit Hypercube (100 paired replicates, `D = 199`, $\alpha = 0.05$)

Format: `Target Hits / False-Positive Screens` out of 100.

| Scenario | `local_max` | `single_sh` | `orig_slope` (`1ebd0da`) | `mult_poisson` | **`mult_quasipoisson`** |
|---|---:|---:|---:|---:|---:|
| `null` (global null) | 0 / 5 | 0 / 5 | 0 / 2 | 0 / 5 | **0 / 5** |
| `common_only` (300k delta peak) | 0 / 2 | 0 / 3 | 0 / **65** | 0 / 2 | **0 / 2** |
| `sharp_1edit_rare` (10,000:1) | 0 / 1 | 100 / 2 | **0** / **90** | 99 / 1 | **99 / 1** |
| `two_edge_rivals` (2-blocker saddle) | 0 / 1 | **0** / 3 | 100 / **94** | 99 / 1 | **99 / 1** |
| `fuzzy_01_only` (1% fuzzy skirt) | 0 / 1 | 0 / **100** | 0 / **100** | 0 / 4 | **0 / 4** |
| `fuzzy_05_only` (5% fuzzy skirt) | 0 / 0 | 0 / **100** | 0 / **100** | 0 / 5 | **0 / 5** |
| `fuzzy_aniso_only` (anisotropic skirt) | 0 / 1 | 0 / **100** | 0 / **100** | 0 / 6 | **0 / 5** |
| `fuzzy_01_plus_2edit_rare` | 0 / 1 | **0** / **100** | 100 / **100** | 100 / 8 | **100 / 8** |
| `fuzzy_01_plus_1edit_rare` | 0 / 1 | 100 / **100** | **0** / **100** | 59 / 8 | **56 / 5** |
| `corr_bg_only` (correlated hub bg) | 0 / 0 | 0 / 0 | 0 / 0 | 0 / 0 | **0 / 0** |
| `corr_bg_plus_rare` | 0 / 0 | **0** / 0 | 100 / **67** | 35 / 0 | **22 / 0** |
| `overdisp_fuzzy_only` ($\phi \approx 5$ clustered) | 0 / 0 | 0 / **100** | 0 / **100** | 0 / **71** | **0 / 3** |
| `overdisp_fuzzy_plus_rare` ($\phi \approx 5$) | 0 / 0 | **0** / **100** | 100 / **100** | 100 / **48** | **100 / 2** |

### Part B — Symmetric Sink Universe from `multi_pilot.py` (100 reps, target `(1, 7)`)

| Mode | `autoseed_sh` | `dir_shoulder` (`multi_shoulder.py`) | `orig_slope` (`1ebd0da`) | **`mult_quasipoisson`** |
|---|---:|---:|---:|---:|
| `null` | 0 / 0 | 0 / 0 | 0 / 2 | **0 / 0** |
| `common_only` | 0 / 0 | 0 / 0 | 0 / **16** | **0 / 0** |
| `same` (`(1,1)+(1,3)+(1,7)`) | **0** / 0 | 100 / 0 | **0** / **49** | **96 / 0** |
| `opposite` (`(1,1)+(7,7)+(1,7)`) | **0** / 0 | **0** / 0 | 100 / **35** | **100 / 0** |
| `weak` (10 copies) | 0 / 0 | 29 / 0 | 0 / 49 | **25 / 0** |
| `spill` (unmodelled direct jump) | 0 / 0 | 100 / 100 | 0 / 49 | 96 / 96 *(see note)* |
| `matched_spill` | 0 / 0 | 3 / 3 | 0 / 19 | **2 / 2** |
| `matched_plus` | 0 / 0 | 100 / 0 | 0 / 49 | **96 / 0** |

*Negative result & identifiability limit:* When a dominant motif mutates directly into a 2-edit target without leaving intermediate 1-edit variants (`spill`), counts alone cannot distinguish a hidden direct-jump mutation from an independent rare motif (both `dir_shoulder` and `mult_quasipoisson` fire 96–100%, dropping to 2–3% once the spill is included in the background `matched_spill`).

### Part C — Real Degree-Preserving Rewired Connectomes (`D = 199`)

- **C1 (Independent real rewired whole-worm global null, 40 independent trials):** `local_max` FWER = **2/40 (5.0%)**, `mult_quasipoisson` FWER = **3/40 (7.5%)**, confirming finite-sample calibration on real correlated connectome rewirings.
- **C2 (Negative methodological lesson — naive edge planting on real rewired fly):** Adding 590 directed edges onto a single 4-clique (`fc0`) to plant 200 dominant + 35 rival-1 + 35 rival-2 + 25 rare-target pairs inflated `fc0`'s out-degree by +590, creating 250,933 cross-pair occurrences of `(3, 3)` and elevating stratum-0 rewiring variance above 25 (`0/5` detected by all four methods). Realistic graph planting must preserve hub degree (e.g. edge-swapped planting) to avoid distorting the degree-preserving null.

### Part D — Real Connectome `limit=128` Suppression Audit (`D = 499`)

- **Whole *C. elegans* (4-clique root, 6,025 distinct keys, 1,334 observed):** `raw_pass` = **15 (15/15 outside top-128)**; passing fixed-size peaks = **2 (ranks 169, 1,311)**.
- **Whole *Drosophila* (4-clique root, 1,374 distinct keys, 396 observed):** `raw_pass` = **38 (35/38 outside top-128)**; passing fixed-size peaks = **8 (5/8 outside top-128, ranks 97–368)**; passing slope shoulder `(1, 14)` at **rank 163**.

---

## 4. Recursive Discovery on *Drosophila*, *C. elegans*, and 18 Matched Trained ANNs

All runs used `draws = 1999`, `swaps = 30`, `alpha = 0.05` (Bonferroni-corrected over `max_tests`), exact C ownership counting, and `nohup` execution with full `.npz` caches and JSON/TSV logs preserved.

### 4.1 Whole *Drosophila* Larval Connectome (`motif 4095`, 2,952 neurons, 63,518 edges)

Across four complementary exploratory runs (`fly_slope16.json`, `fly_slope16_compact.json`, `fly_slope16_deep.json`, `fly_slope16_spine.json`), we discovered **43 unique passing motifs spanning 6 to 11 neurons** (all 100% bilateral across left and right hemispheres because all 3 starting 4-cliques are commissural MBON hubs sharing neurons `1464` and `1897`).

**Key role of multiplicative parallel-slope shoulders (all suppressed by `limit=128`):**
- At `k = 6 -> 7`, under `(48, 224)`, peak `(7,)` exploded to 163,635 sets, while our 2-edit parallel-slope detector recovered `(55,)` (`6,405 vs 0.21`, `pred=559.2`, `G_adj=283.5`, $p_{\text{skirt}}=6.4\times 10^{-64}$, **rank 246**).
- Under compact peak `(7, 15)` (`558 sets`, `MNI=5`), the 2-step `width=2` screen (`166,177` distinct 8-node signatures) recovered four 2-edit slope shoulders at pooled ranks **5,528–8,284** (including collinear `b==c` shoulder `(1472, 2944)`, `62,758 vs 0.11`, `G_adj=15,052`).
- Along the compact `width=1` spine (`fly_slope16_spine.json`, targeting 16 neurons), **two 2-edit parallel-slope shoulders** unlocked deep recursion from 6 to 11 neurons while reconstructing an **unlabelled layered Mushroom Body micro-circuit**:

| Depth $k$ | Step & Kind | Observed | Expected | Slope Detail | MNI | Dominant Cell Types of Added Role |
|---:|---|---:|---:|---|---:|---|
| 6 | `(7, 15)` peak | 558 | 0.00 | — | **5** | `NA` (5), `CN` (4) receiving from 3–4 core MBONs |
| 7 | `(3648,)` **2-edit shoulder** | 517 | 2.77 | pred 150.5, `G_adj=84.4`, **rank 150** | **4** | `KC` (5), `MBON` (2) driving core MBONs + both `CN`s |
| 8 | `(67,)` peak | 1,479 | 14.43 | — | **3** | `pre-DN-VNC` (3), `CN` (3) integrating MBONs + KC bypass |
| 9 | `(47104,)` peak | 4,171 | 0.31 | — | **1** | `MBON` (4), `MB-FFN` (3) projecting to core + `CN`s + `pre-DN-VNC` |
| 10 | `(326,)` **2-edit shoulder** | 2,766 | 0.39 | pred 298.7, `G_adj=25.8`, **rank 1,646** | **1** | `pre-DN-VNC` (1), `CN` (1) integrating MBONs + KC + `MB-FFN` |
| 11 | `(7168,)` peak | 150,902 | 1,233.1 | — | **1** | `KC` (89), `MBIN` (1) driving 3 core MBONs |

**Scientific judgement on extending beyond 16 neurons (4-clique root):** Extending further along the `4095` root is **not scientifically justified** for independent motif discovery. Distinct-neuron support (`MNI`) collapses smoothly `5 → 4 → 3 → 1` by depth 9 (pinning role 0 to a single MBON), and the sole passing extension at `k = 10 → 11` (`7168`) adds 89 parallel Kenyon cells, turning further growth into combinatorial subset enumeration $\binom{91}{m}$ around one Mushroom Body core rather than independent motif replication.

### 4.2 *Drosophila* Early Sensory Relays (`motif 602`, 468 neurons, 3,093 edges)

Unlike the 3 MBON 4-cliques, `fly early` has 3,032 motif-602 seeds distributed broadly across antennal-lobe local interneurons (`LN`) and projection neurons (`PN`). Recursive discovery (`fly_early_602_beam3.json`, `beam-width=3`, 15 screens) grew from 4 → 5 → 6 → 7 → 8 → **9 neurons** through two slope shoulders (`(65, 544)` at $k=6$ and `(65, 544, 2688)` at $k=7$) before **naturally terminating at 9 neurons** (0 passing 10-neuron children across both independent growth paths `(65, 544, 2688, 2688, 1088)` and `(65, 320, 1120, 2688, 1056)`, both yielding `5,094 vs 895`, `p = 0.0025`):

- **Unlabelled cell-type purity:** Across the 9 structural roles, roles `0, 2, 4, 6` are **100% `LN`** (`[3, 3, 4, 15]` distinct neurons) and roles `1, 3, 5, 8` are **100% `PN`** (`[13, 16, 11, 19]` distinct neurons; role 7 is 10 `PN` / 2 `LN`), reconstructing an alternating `LN ↔ PN` bipartite recurrent circuit without using cell-type labels.
- **Within-brain bilateral spatial replication:** The 9-neuron motif replicates independently in **Left-only (42 sets)**, **Right-only (2,103 sets)**, and **Bilateral (2,949 sets)** subgraphs (`MNI = 3`).

### 4.3 *C. elegans* Connectome and Parallel-Slope Falsification of Legacy Shoulders

- **Whole *C. elegans* (`motif 4095`, 279 neurons, 2,194 edges, `worm_slope16.json`):** Only peak `(3, 7)` passed (`485 vs 27.5`, `p = 0.0025`, `MNI = 7`, bilateral interneuron/motor hub) and naturally terminated at 6 neurons (0 passing 8-node children). Crucially, the two legacy single-blocker shoulders `(3, 3)` (`393 vs 36.7`) and `(7, 96)` (`367 vs 36.9`) that produced depth-8 chains in `pilot/night_findings.md` were **completely explained by 1-edit parallel-slope skirts** (`predicted_skirt = 584.3` vs `excess = 356.3`, and `601.1` vs `330.1`, residual = `0.0`).
- **Whole *C. elegans* (`motif 602`, `worm_whole_602.json`):** 8,088 seeds yielded one massive 5-node shared-target peak `(5,)` (`61,466 vs 28,854`, `MNI = 81`, replicating in Left-only 2,516 and Right-only 4,187 sets).
- **Higher *C. elegans* (`motif 602`, 82 neurons, `worm_higher_602.json`):** 1,391 seeds yielded two 6-node peaks `(1, 549)` (`468 vs 45.0`, `MNI = 1`, AVAR-pinned) and `(5, 545)` (`404 vs 43.1`, `MNI = 5`), terminating at 6 neurons.

### 4.4 Biological Connectomes vs 18 Matched Trained Artificial Neural Networks

We compared biological circuits against **18 size- and edge-matched trained RNNs** (six existing `worm8101..8106` higher RNNs, six existing `fly8101..8106` early RNNs, and six newly trained whole-worm-sized `wormwhole8101..8106` RNNs via `train_whole_worm.py` achieving 97.3–98.4% dense / 84.2–86.2% pruned-refit digit-classification accuracy):

| System (Nodes, Edges) | Motif | Bio Seeds | ANN Seeds (6 models) | Bio Max Depth ($k$) & Passing | ANN Max Depth ($k$) & Passing (6 models) |
|---|---|---:|---:|---|---|
| `worm whole` (279, 2,194) | `4095` | 6 | **0 / 6** (`[0,0,0,0,0,0]`) | $k=6$ (1 peak, `MNI=7`) | **No seeds** (0/6 form any 4-clique) |
| `worm whole` (279, 2,194) | `602` (`w=1`) | 8,088 | 47–184 (44×–172× fewer) | $k=5$ (`61,466 vs 28,854`, shared target) | 3/6 pass at $k=5$ (22–57 copies, chains), **0/6 reach $k=6$** |
| `worm higher` (82, 479) | `602` (`w=2`) | 1,391 | 5–91 (15×–278× fewer) | $k=6$ (2 peaks: `468`, `404`) | **0 / 6 pass** at any depth |
| `fly early` (468, 3,093) | `602` (`w=1`) | 3,032 | 19–58 (52×–160× fewer) | **$k=9$** (21 passing across $k=5\text{–}9$, `LN↔PN`, bilateral) | 2/6 pass at $k=5$ (20 vs 0.34), **0/6 reach $k=6$** |
| `fly whole` (2,952, 63,518) | `4095` | 3 | *(no 2,952-node RNN)* | **$k=11$** (43 unique passing, MBON–CN–KC–pre-DN-VNC) | — |

**Key comparative finding:** Trained RNNs are not entirely devoid of local structure—3/6 whole-worm RNNs and 2/6 early-fly RNNs form sparse, statistically significant 5-node feedforward/chain extensions (~20–57 copies)—but **0/18 trained RNNs** across all three size/density regimes form a reciprocal 4-clique or sustain recursive motif growth to 6+ neurons, whereas biological connectomes exhibit 15×–278× higher seed density, reciprocal 4-clique cores, and multi-level hierarchical extensions reaching 6 neurons in *C. elegans* and 9–11 neurons in *Drosophila*.

---

## 5. Exploratory Adaptive Discoveries vs Independent Confirmatory Validation

We explicitly distinguish:
1. **Exploratory adaptive search** (all multi-step beam searches above, where child parents are selected adaptively from passing results on the same specimen).
2. **Fresh-seed fixed-target confirmatory validation** (`analyze_connectome_comparison.py`, independent RNG seeds `99991–99993`, `D = 499` fresh rewiring draws, Bonferroni-corrected over the fixed panel): **13 / 13** pre-specified targets—8 *Drosophila* whole peaks/shoulders spanning $k = 6\text{–}11$, 4 *Drosophila* early shoulders/peaks spanning $k = 6\text{–}9$, and *C. elegans* `(3, 7)`—passed at the minimum attainable `p_raw = 0.0020` (`p_bonf = 0.0020–0.0160`), with every observed count exceeding the fresh null maximum by 2× to >1,000×.
3. **Scope of validation:** Fresh-seed testing rules out Monte Carlo or seed-stream artifacts, and Left-only vs Right-only replication in `fly early` (`42` vs `2,103` sets at $k=9$) provides within-brain disjoint-neuron replication. Population-level biological generalisation still requires independent connectome specimens, synaptic sign/weight modelling, and ANNs trained on richer recurrent sensorimotor tasks beyond 8×8 digit classification.

---

## 6. Saved Artifacts & Reproducible Commands

- **Core detector & tests:** `slope_search.py`, `test_slope_search.py`
- **Benchmarks:** `bench_slope_methods.py`, `slope_benchmark.json`, `slope_benchmark.log`
- **Trained whole-worm RNNs:** `train_whole_worm.py`, `models/wormwhole8101.npz`–`models/wormwhole8106.npz`
- **Discovery outputs:** `fly_slope16.json`, `fly_slope16_compact.json`, `fly_slope16_deep.json`, `fly_slope16_spine.json`, `fly_early_602.json`, `fly_early_602_deep16.json`, `fly_early_602_beam3.json`, `fly_early_602_m8101..8106.json`, `worm_slope16.json`, `worm_higher_4095.json`, `worm_higher_602.json`, `worm_higher_602_m8101..8106.json`, `worm_whole_602.json`, `worm_whole_602_m8101..8106.json`
- **Comparative & confirmatory audit:** `analyze_connectome_comparison.py`, `connectome_comparison_summary.json`, `connectome_comparison.log`
- **Local raw `.npz` caches** (git-ignored via `connectome/.gitignore` `run/*_cache/`): preserved on disk for zero-recomputation replay via `slope_search.replay_cache()`.
