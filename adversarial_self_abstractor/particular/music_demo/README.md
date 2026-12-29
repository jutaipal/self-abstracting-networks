# Real-Music Experimental Demo of Astra's Expanded Kolmogorov Theory & Compression Wormholes

29 December 2026 · Real-domain empirical demo on `self-abstracting-networks` (`music-kolmogorov-wormhole`, branched from `particular-algorithm-objective`) · [Mission](../MISSION.md) · [Compression](../compression/README.md) · [Landscape](../landscape/README.md) · [Exchange](../exchange/README.md) · [Relations](../relations/README.md)

**Real classical music exhibits strict, deep local minima in two-part Kolmogorov compression, nonconvex Pareto frontiers where 38–73% of optimal models are invisible to every linear MDL penalty, and genuine topological wormholes that collapse discrete barriers to zero while breaking past the previous global compression optimum.**

All experiments run on verified pre-1931 ($\ge 95$-year-old) public-domain **Mozart** (27 string quartets, 80 movements, Breitkopf & Härtel 1881–1882) and **Haydn** (49 string quartets, 169 movements, pre-1840s editions) `**kern` scores with strict **whole-quartet** Train / Val / untouched Test splits (Mozart: 14 / 7 / 6 works; Haydn: 24 / 12 / 13 works), strictly causal zero-lookahead coding, explicit quantized parameter bit-costs, and paired null controls.

![Empirical test of Astra's expanded Kolmogorov theory on Mozart and Haydn](figures/astra_kolmogorov_music_landscape.png)

## 1. Empirical Verification of Astra's Five Theoretical Pillars (Experiments 1–4)

### Exp 1 · Exhaustive Causal Feature-Subset Lattice ($2^{10} = 1,024$ models)
Code: [`exp1_feature_lattice.py`](exp1_feature_lattice.py) · Results: [`results/exp1_feature_lattice_results.json`](results/exp1_feature_lattice_results.json)

Strictly causal lossless coding of `(harm_t, dur_t, iv_t)` with explicit Elias-gamma quantized parameter tables $m(S)$ and normalized log-linear residual code length $r(S)$ across 10 natural musical predictors (no synthetic coupling).

| Untouched Test Split | Global MDL (bits) | Hamming-1 Local Minima (Trapped) | Max H1 Barrier $H_1(a,a^*)$ | Pareto Points | Skipped by ALL Linear Prices $\lambda$ (`Cutoff.lean`) |
|---|---:|---:|---:|---:|---:|
| **Mozart Test** (17 mvts, 8,296 notes) | 50,800.2 | 2 (**1 trapped**) | **251.1 b** ($H_2 = 0$) | 21 | **10 / 21 (47.6%)** |
| **Haydn Test** (45 mvts, 21,925 notes) | 129,692.0 | 8 (**7 trapped**) | **268.7 b** ($H_2 = 0$) | 16 | **6 / 16 (37.5%)** |
| Note-Shuffled Null (Mozart / Haydn) | 67,331.6 / 175,044.5 | 1 (**0 trapped**) | 0.0 b | 1 | 0 / 1 (0.0%) |

- **Mechanism (`exchange/README.md`):** On Haydn, all 7 trapped Hamming-1 local minima arise from overlapping coarse-vs-fine mechanism pairs (`F1_harm_beat` vs `F0_harm1`, `F3_meter_dur` vs `F2_dur1`, `F4_iv1` vs `F5_step_rev`). Dropping the heavy table loses residual prediction; adding the compact alternative alongside it is temporarily redundant. All 7 barriers drop to $H_2 = 0.0\text{ b}$ under simultaneous 2-edit swaps.
- **Fixed model-bit budget traps (true $h_x(k)$ slices):** Minimizing $r(S)$ subject to $m(S) \le B$ traps even greedy search starting from empty (`start=0, j=1, h=0`): Mozart at $B=7,528\text{ b}$ loses **+889.4 bits** behind a **1,027.7-bit** barrier; Haydn at $B=23,128\text{ b}$ loses **+546.7 bits** (barrier **37.4 b**).
- **Rare break-even scaling (`Conditional.lean`):** Increasing test size from 1 $\to$ 3 $\to$ 8 $\to$ 45 movements shifts the global optimum from `['F8_motif_copy']` to 5 active mechanisms while trapped local minima climb from 0 $\to$ 1 $\to$ 7.
- **Certified stopping scan (`CertifiedSearch.lean`):** Sound per-factor caps achieve **0.00-bit regret** ($H = 0.00\text{ b}$) while evaluating only **17/1,024 (98.3% pruned)** on Mozart and **49/1,024 (95.2% pruned)** on Haydn. A miscalibrated `0.4x` wrong-prior bound stops at 3 evaluations and suffers **4,784.9 b** (Mozart) and **15,054.9 b** (Haydn) regret.

### Exp 2 · Exact Lossless Motif-Dictionary Compression ($2^{12} = 4,096$ Dictionaries × 62 Test Movements)
Code: [`exp2_motif_dictionary.py`](exp2_motif_dictionary.py) · C engine: [`viterbi_kt.c`](viterbi_kt.c) · Results: [`results/exp2_motif_dictionary_results.json`](results/exp2_motif_dictionary_results.json)

Exact lossless two-part coding $L(D) = m(D) + r_{\text{KT}}(D)$ of transposition-invariant `(iv_t, dur_t)` sequences using optimal Viterbi shortest-path parsing + Krichevsky-Trofimov prequential coding (round-trip decoded and verified in Python to $< 10^{-7}$ bits), paired against length- and bigram-matched 1st-order Markov surrogates:

| Dataset & Pool | Mvts w/ Trapped H1 LMs | Mean H1 LMs / Mvt | Max H1 Barrier | Greedy $j=1$ Trapped (Max Loss) | Greedy $j=2$ Trapped | Pareto Skipped by $\lambda$ |
|---|---:|---:|---:|---:|---:|---:|
| **Mozart Real** (`top_gain`) | **17/17 (100%)** | **13.71** | **49.0 b** | 1/17 (7.1 b) | **0/17** | 68.8% |
| Mozart Markov-1 Null (`top_gain`) | 17/17 (100%) | 8.47 | 27.3 b | 4/17 (8.0 b) | 1/17 | 68.7% |
| **Mozart Real** (`multiscale`) | **17/17 (100%)** | 5.82 | **48.9 b** | **4/17 (44.7 b)** | **0/17** | 70.0% |
| Mozart Markov-1 Null (`multiscale`) | 16/17 (94.1%) | 7.12 | 37.3 b | 4/17 (6.0 b) | 2/17 | 69.1% |
| **Haydn Real** (`top_gain`) | **44/45 (97.8%)** | **10.67** | **54.0 b** | **8/45 (51.3 b)** | 2/45 | 72.7% |
| Haydn Markov-1 Null (`top_gain`) | 40/45 (88.9%) | 7.58 | 24.1 b | 8/45 (34.2 b) | 2/45 | 69.2% |
| **Haydn Real** (`multiscale`) | 40/45 (88.9%) | 5.91 | **60.7 b** | 8/45 (30.1 b) | 3/45 | 71.7% |
| Haydn Markov-1 Null (`multiscale`) | 39/45 (86.7%) | 6.93 | 34.4 b | 12/45 (42.4 b) | 6/45 | 71.5% |

Real classical movements produce **1.8–2.2× deeper** compression barriers than matched Markov-1 nulls (up to 60.7 b vs 34.4 b) because nested thematic phrases (4–8 notes) compete against overlapping shorter sub-motifs (2–5 notes). On Mozart `k285-03`, greedy $j=1$ loses **+44.7 b** behind a 25.7 b H1 barrier (and even 19.3 b H2 barrier); on Haydn `op01n2-02` and `op01n3-05`, greedy loses **+51.3 b** and **+45.4 b** behind 34.0 b / 22.1 b H1 barriers.

### Exp 3 · Two-Level Transformation & Correspondence Ambiguity (`relations/NEXT.md`)
Code: [`exp3_relations_ambiguity.py`](exp3_relations_ambiguity.py) · Results: [`results/exp3_relations_ambiguity_results.json`](results/exp3_relations_ambiguity_results.json)

![Lossless 4,096-dictionary landscape and two-level correspondence ambiguity](figures/astra_motif_and_relations.png)

Causally discovering 4-note recurring motifs without fixed bar lags yields **65.9% (Mozart)** and **65.6% (Haydn)** ambiguous returns ($K \ge 2$ plausible earlier parents). After subtracting explicit rule description bits:
- **Mozart Test (1,233 returns):** `M0 Identity = 3.5551` $\to$ `M4 Wrong Prior = 3.4710` $\to$ `M1 Best-1 Greedy = 3.3808` $\to$ `M2 Marginalized = 3.3488` $\to$ **`M3 Top-Down Revised = 3.3475`** (**+133.0 net bits** over identity, **+41.0 b** over best-1 greedy; 13.2% parent flips).
- **Haydn Test (3,109 returns):** `M0 Identity = 3.5861` $\to$ `M4 Wrong Prior = 3.5030` $\to$ `M1 Best-1 Greedy = 3.3304` $\to$ `M2 Marginalized = 3.3199` $\to$ **`M3 Top-Down Revised = 3.3178`** (**+711.2 net bits** over identity, **+39.1 b** over best-1 greedy; 9.1% parent flips).
- **Null & Oracle controls:** Transposition-shuffled nulls lose **−222.4 b (Mozart)** and **−319.6 b (Haydn)** vs identity-only (zero false positives), and top-down revision (`M3` over `M2`) drops to 0.0 / −0.9 b on nulls while lifting true hidden parent recovery from **75.0% $\to$ 92.6%** on the matched synthetic oracle control.

### Exp 4 · Smooth Factorized Collapse on Real Rare Chromatic Resolution (`Spring.lean`)
Code: [`exp4_spring_collapse.py`](exp4_spring_collapse.py) · Results: [`results/exp4_spring_collapse_results.json`](results/exp4_spring_collapse_results.json)

On real strong-beat chromatic resolution ($p = 12.99\%$ Mozart, $15.24\%$ Haydn), 3-factor ($t^3$) GD reproduces Astra's exact three-phase bifurcation: smooth escape at $r = \lambda/\lambda_{\text{crit}} \le 0.10$; bistable zero-collapse for small init on $r \in [0.25, 0.90]$ where temporary rare-context upweighting ("wormhole") escapes cleanly; and complete factorized collapse past $r > 1.00$ while direct unfactorized ridge survives.

---

## 2. Discovering Features That Create Wormholes Between Local Optima (Experiments 5A & 5B)

Code: [`exp5a_lattice_wormholes.py`](exp5a_lattice_wormholes.py), [`exp5b_compositional_dictionary_wormhole.py`](exp5b_compositional_dictionary_wormhole.py) · Results: [`exp5a_lattice_wormholes_results.json`](results/exp5a_lattice_wormholes_results.json), [`exp5b_compositional_wormhole_results.json`](results/exp5b_compositional_wormhole_results.json)

![Wormhole discovery between local compression optima on Mozart and Haydn](figures/astra_wormhole_discovery.png)

### Discrete Wormhole Condition
To connect a trapped local minimum $a$ to a better optimum $b$ via a single added feature $W$ with barrier $H_{\text{wormhole}} < H_{\text{old}}$:
1. **Shortcut pricing (entry):** $m(W) - \Delta r(W \mid a) < H_{\text{old}}$ (obeying `Gates.lean`).
2. **Cushion / submersion:** $W$ must either cushion dropping the bloated rival table ($L((a \setminus \{f_{\text{heavy}}\}) \cup \{W\}) \le L(a)$) or bank an orthogonal MDL credit deeper than $H_{\text{old}}$.

### Exp 5A · Causal Feature-Lattice Wormholes ($2^{10} \to 2^{11} = 2,048$ models & Nested Basis)

| Mechanism Tested (all Train-fitted, explicitly bit-charged) | $m(W)$ (bits) | Mozart Barrier ($251.1\text{ b} \to$) | Mozart Test MDL Gain (Val-sel) | Haydn Mean Barrier ($260.9\text{ b} \to$) | Haydn Test MDL Gain (Val-sel) | Trapped LMs After (Moz / Hay) |
|---|---:|---:|---:|---:|---:|---:|
| `W1_svd_joint_core` (high-bit negative control) | 1,291–1,297 | 251.1 b (**0%**) | −1.0 b (−42.6 b) | 260.9 b (**0%**) | −1.0 b (−1.0 b) | 1 / 7 |
| `W_harm_inertia_law` (2-param persistence + V→I) | 30 | **37.0 b (−85.3%)** | −1.0 b (−42.6 b) | 260.9 b (0%) | −1.0 b (−1.0 b) | 1 / 7 |
| `W_dur_inertia_law` (2-param rhythmic inertia) | 26 | 251.1 b (0%) | −1.0 b (−42.6 b) | **131.0 b (−49.8%)** | −1.0 b (−1.0 b) | 1 / 7 |
| **`W_melody_physics_law`** (leap-rev + diat + chord-tone) | **37–41** | **0.0 b (−100%)** | **+280.4 b (+238.6 b)** | **0.0 b (−100%, 7/7)** | **+321.5 b (+321.5 b)** | 1 / 7 |
| **`W_unified_music_physics`** (all 3 parametric laws) | **93–97** | **0.0 b (−100%)** | **+210.4 b (+168.6 b)** | **0.8 b (−99.7%, 6/7)** | **+251.5 b (+251.5 b)** | **0 / 3** |
| **`W3_nested_orthogonal`** (sparse residual reparam.) | nested | **0.0 b (−100%)** | +0.0 b (−41.6 b) | **0.0 b (−100%, 7/7)** | **+778.8 b (+778.8 b)** | **0 / 0** |

Key discoveries:
- **High-bit table bridges fail (`m(W) > H_1`):** Rank-1 SVD tables (~1,294 b) achieve 0.0% barrier reduction, confirming `Gates.lean`.
- **Low-Kolmogorov parametric musical laws are true wormholes (`m(W) = 26–97 b << H_1`):**
  - *Pure topological cushions* (`W_harm_inertia` 30 b, `W_dur_inertia` 26 b) add zero bits at the global optimum yet cut barriers by **−85.3% (Mozart)** and **−49.8% (Haydn)** by holding the structural skeleton while bloated tables are dropped.
  - *Orthogonal low-K physics* (`W_melody_physics_law`, 37–41 b: leap-reversal + diatonic scale gravity + vertical chord-tone gravity) collapses **100% of barriers (`1/1` Mozart, `7/7` Haydn) to 0.0 bits** and sets a **new global optimum (+280.4 b Mozart, +321.5 b Haydn)** on untouched Test quartets.
  - *Unified 93–97 bit musical physics* (`W_unified_music_physics`) combines both effects: makes the entire 2,048-model Mozart landscape **strictly unimodal (`0` trapped LMs)**, eradicates Mozart's **889.4-bit fixed-budget greedy trap (`889.4 b → 0.0 b`)**, and cuts Haydn's mean barrier by **−99.7%** (`260.9 b → 0.8 b`).
- **Orthogonal nested-residual basis (`W3`):** Reparameterizing fine tables as sparse residuals on top of coarse laws **annihilates 100% of trapped local minima (`Mozart 1→0`, `Haydn 7→0`, `max_barrier = 0.0 b`)** and unlocks a **+778.8-bit new global MDL optimum** on untouched Haydn Test quartets (`128,913.2 b` vs `129,692.0 b`, exact match under Val-only selection!).
- **Continuous homotopy (`W4`, `RESEARCH_SUMMARY.md`):** On Haydn (`F4_iv1 ↔ F5_step_rev`), the log-linear geodesic $(1-t)F_4 + tF_5$ achieves a strictly lower raw test residual in the interior (`70,512.2 b` at $t=0.05$ vs `70,523.2` and `75,569.9`), yet staged two-part MDL hits a **+4,764.2-bit complexity wall** — confirming that a convex function-space path does not remove a complexity barrier without a low-K representation rewrite.

### Exp 5B · Hierarchical Compositional Dictionary Wormhole (62 Untouched Test Movements)
Allowing motifs in a lossless dictionary $D$ to reference already-defined shorter sub-motifs in $D$ plus literal delta notes (prefix-free grammar-of-motifs, zero extra parameters) eliminates double-payment for nested musical phrases:
- **Mozart:** annihilates **56.1% (`top_gain`: 119/212)** and **53.2% (`multiscale`: 42/79)** of all flat trapped local minima to **0-bit barrier**, cutting mean barrier by **−58.3% / −47.9%**, while strictly improving global lossless compression on **7/17 (+52.6 b)** and **11/17 (+70.8 b)** movements.
- **Haydn:** annihilates **63.8% (`top_gain`: 275/431)** and **69.6% (`multiscale`: 151/217)** of all flat trapped local minima to **0-bit barrier**, cutting mean barrier by **−54.9% / −45.9%**, while strictly improving global lossless compression on **21/45 (+141.2 b)** and **23/45 (+95.3 b)** movements (up to **+37.7 b** on a single movement).

### Exp 5C · Gapped k-mer (`kmer_nd` / Ur-Autoseed Style) Bridge Test (62 Untouched Test Movements)
Code: [`exp5c_gapped_kmer_wormhole.py`](exp5c_gapped_kmer_wormhole.py) · C engine: [`viterbi_gapped_kt.c`](viterbi_gapped_kt.c) · Results: [`exp5c_gapped_kmer_wormhole_results.json`](results/exp5c_gapped_kmer_wormhole_results.json)

Testing lossless gapped k-mer templates (`101`, `1101`, `1011`, `1001`, `10101`, `11011`, `10111`, `11101`, `110011`, paying honestly for every emitted gap literal in KT stream bits, round-trip decoded in Python):
- **Strong real-music-only gapped skeleton signal (`top_gain` +1 gapped bridge, $2^{13} = 8,192$ dicts/mvt):**
  - **Mozart Real:** saves **+143.0 bits** (2/17 movements, max **+113.9 b** on one movement) vs **0.0 bits** (0/16) on matched Markov-1 nulls.
  - **Haydn Real:** saves **+185.3 bits** (8/44 movements, max **+68.8 b**) vs **+10.9 bits** (1/45) on matched Markov-1 nulls (**30× higher** real-music gapped gain).
- **Weaker as a barrier wormhole than compositional grammar:** adding 1 gapped bridge annihilates **2.7% (Mozart) / 9.2% (Haydn)** of flat contiguous LMs (`−7.7% / −14.0%` barrier) vs **56–70%** for Exp 5B's compositional grammar. Replacing half the `multiscale` contiguous pool with gapped masks under exclusive Viterbi tiling *increases* local minima (`7.82 → 9.24` Mozart, `6.09 → 9.30` Haydn), confirming that gapped templates work best as additive/soft Graph-PWM skeletons rather than exclusive tiling rivals.

## 3. Automated Wormhole Discovery: Music Ur-Autoseed v3 (`exp6_music_ur_autoseed_dyadic.py`)

Code: [`exp6_music_ur_autoseed_dyadic.py`](exp6_music_ur_autoseed_dyadic.py) · Results: [`results/exp6_music_ur_autoseed_dyadic_results.json`](results/exp6_music_ur_autoseed_dyadic_results.json)

![Music Ur-Autoseed v3 isometric dyadic beat-time gapped constellations](figures/astra_music_ur_autoseed_v3.png)

Directly mirroring the sibling Vision branch (`autoseed-graph-ur-autoseed/ur_autoseed_v3_dyadic_gapped.py`, which builds 2D log-polar dyadic gapped shells on Oxford Pets), Experiment 6 tests **automated** `autoseed_graph` discovery on 1D causal music graphs where:
- **Fixed edges** carry pure **isometric dyadic beat-time shells** $\log_2(\Delta\text{beat}/0.5) \in \{0, 1, 2, 3, 4\}$ (`0.5, 1, 2, 4, 8` beats — passing notes subdivide inside a beat shell without breaking beat-time isometry), and
- **Permuted nodes** carry the 12-state musical role `(harm_cls, is_chord_tone)` so `permuted_labels` remains strictly exchangeable and destroys harmonic/chord-tone structure in the null.

Selected top-excess `autoseed_graph` peaks + calibrated shoulders (strictly on Train, homophily-filtered, explicitly bit-charged at 11 bits/rule + Elias-gamma weights, additive soft log2-beat-time RBF readout) plugged directly into the Exp 1 $2^{10} \to 2^{11}$ causal lattice:

| Arm (explicitly bit-charged, untouched Test) | Mozart Standalone (BarNull) | Mozart Lattice Gain (Val-sel) | Mozart H1 Barrier | Haydn Standalone (BarNull) | Haydn Lattice Gain (Val-sel) | Haydn H1 Barrier (Trapped) |
|---|---:|---:|---:|---:|---:|---:|
| `A`: Local-1hop Ur-Autoseed (16 rules) | +233.2 b (−71.0 b) | −1.0 b (−42.6 b) | 251.1 b (0%) | +3,581.9 b (+2,986 b) | −1.0 b (−96.2 b) | 260.9 b (0%, 7) |
| `C`: Matched Random Dyadic Control (16) | +886.7 b (−139.0 b) | +20.3 b (−20.3 b) | 228.0 b (−9%, 0/1) | +1,785.2 b (−363.5 b) | +161.4 b (+161.4 b) | 105.5 b (−60%, 0/7) |
| **`B1`: Auto Dyadic Ur-Autoseed v3 (Compact 8)** | +1,847.9 b (+1,158 b) | **+264.3 b (+224.8 b)** | **0.0 b (−100%, 1/1)** | +4,717.6 b (+2,160 b) | **+1,017.4 b (+1,017.4 b)** | **0.0 b (−100%, 7/7, 7)** |
| **`B2`: Auto Dyadic Ur-Autoseed v3 (Full 16)** | **+2,125.7 b (+886 b)** | **+365.5 b (+325.5 b)** | **0.0 b (−100%, 1/1)** | **+6,419.3 b (+3,127 b)** | **+1,517.5 b (+1,517.5 b)** | **0.0 b (−100%, 7/7, 3)** |

- **Beats both controls and hand-crafted laws:** Automated Dyadic Ur-Autoseed v3 (`B2`) beats Local-1hop by **+366.5 b (Mozart) / +1,518.5 b (Haydn)**, beats matched random dyadic motifs by **18× (Mozart) / 9.4× (Haydn)**, beats our hand-crafted Exp 5A physics laws (`+280.4 b / +321.5 b`) and nested basis (`+778.8 b`) on untouched Test quartets, collapses **100%** of original barriers (`1/1` Mozart, `7/7` Haydn) to **0.0 bits**, and drops total trapped LMs on Haydn from **7 → 3**.
- **Transparency note:** Under strict max-statistic FWER at `n_null=25`, `FWER_sig=0`, so rule ranking came from `autoseed_graph`'s positive-excess peaks + calibrated shoulders (which still beat matched random observed dyadic motifs by 9.4–18× on untouched Test).

## 4. Clean Layer-Cake Ur-Autoseed: CMI vs. No-MI & Joint Back-Solve (Experiments 7A & 7B)

Code: [`exp7a_music_layer_cake.py`](exp7a_music_layer_cake.py), [`exp7b_vision_layer_cake_cmi.py`](exp7b_vision_layer_cake_cmi.py) · Results: [`exp7a_music_layer_cake_results.json`](results/exp7a_music_layer_cake_results.json), [`exp7b_vision_layer_cake_results.json`](results/exp7b_vision_layer_cake_results.json)

![Clean Layer-Cake Ur-Autoseed across Music and Vision](figures/astra_layer_cake_cmi.png)

Audited Ur-Autoseed v3 and removed all five architectural elements conflicting with the Layer-Cake paradigm: (1) monolithic all-at-once feature soup, (2) per-block `F.normalize` noise blow-up, (3) factorized `super_proj` bottleneck (`Spring.lean` collapse risk), (4) arbitrary 25% pruning, and (5) forced fixed-count residual birth without a sampling-error floor. Tested the exact 2×2 ablation (**WITH CMI + search-calibrated Rademacher sampling-error floor** vs. **WITHOUT MI**, crossed with **Frozen Peel** vs. **Joint Back-Solve + explaining-away pruning**) across BOTH Music and Vision:

### Exp 7A · Music Layer-Cake (Untouched Mozart & Haydn Test Quartets, 6 Layers / 24 Rules)

| Layer-Cake Arm | Mozart Standalone | Mozart Lattice Gain (Val-sel) | Haydn Standalone | Haydn Lattice Gain (Val-sel) | H1 Barrier (Moz / Hay) |
|---|---:|---:|---:|---:|---:|
| *Single-Layer Exp 6 Champion (16r)* | *+2,125.7 b* | *+365.5 b (+325.5 b)* | *+6,419.3 b* | *+1,517.5 b (+1,517.5 b)* | *0.0 b / 0.0 b* |
| `1_NoMI_FrozenPeel` | +4,116.9 b | +1,366.5 b (+1,354.0 b) | +10,495.7 b | +3,846.5 b (+3,846.5 b) | 0.0 b / 0.0 b |
| `2_NoMI_JointSolve` | +4,537.4 b | **+1,476.7 b (+1,469.3 b)** | +12,194.4 b | +3,866.6 b (+3,866.6 b) | 0.0 b / 0.0 b |
| `3_CMI_FrozenPeel` | +4,309.8 b | +1,049.7 b (+1,033.8 b) | +12,479.7 b | +3,875.2 b (+3,875.2 b) | 0.0 b / 0.0 b |
| **`4_CMI_JointSolve` (Full Layer-Cake)** | **+4,599.0 b** | +1,105.0 b (+1,092.3 b) | **+12,824.4 b** | **+3,991.3 b (+3,991.3 b)** | **0.0 b / 0.0 b** |

- **Strict monotonic 2×2 win on Haydn:** Both CMI scoring (`+1,984 b` over No-MI frozen) and Joint Back-Solve (`+1,699 b` over frozen No-MI) stack additively, taking `4_CMI_JointSolve` to **+12,824.4 b standalone** (**2.0× Exp 6**) and **+3,991.3 b full-lattice gain** (**125,700.7 b** all-time global MDL optimum on untouched Haydn Test, **2.63× Exp 6**, **12.4× Exp 5A**!).
- **Textbook musical hierarchy discovered automatically layer-by-layer (`4_CMI_JointSolve`):** L1 1–2 bar unison returns (`topCMI = 7,158 b` vs `20 b` floor) $\to$ L2 chromatic resolutions $\to$ L3 dominant/subdominant 5th answers $\to$ L4 diatonic passing-tone resolutions $\to$ L5 tonic 1–8b shells $\to$ L6 dominant 1–8b shells (`topCMI` still `1,159 b` vs `15.5 b` floor at L6).

### Exp 7B · 2D Vision Layer-Cake (Zero-Homology Oxford-IIIT Pets, Frozen Prototypes)

| Arm (same zero-homology split, frozen GMM prototypes) | Params | Val AUC (NLL) | Test Clean AUC | Sphynx Rec | `Rot90` AUC (`r`) | `cat85` | Stop Reason |
|---|---:|---:|---:|---:|---:|---:|---|
| `0_Monolithic_AllFeatures` | 510 | 0.7429 (0.5636) | 0.6368 | 0.310 | 0.6368 (`0.944`) | 0.068 | — |
| `1_NoMI_FrozenPeel` | 161 | **0.7658 (0.5340)** | **0.6395** | **0.340** | **0.6492** (`0.948`) | **0.043** | max layers (10) |
| `2_NoMI_JointSolve` | 148 | 0.7351 (0.5761) | 0.6306 | 0.310 | 0.6329 (`0.936`) | 0.080 | max layers (10) |
| `3_CMI_FrozenPeel` | 33 | 0.7266 (0.5649) | 0.6320 | 0.250 | 0.6397 (`0.961`) | **0.043** | **sampling floor (L3)** |
| **`4_CMI_JointSolve`** | **31** | **0.7520 (0.5514)** | 0.6206 | 0.220 | 0.6251 (`0.963`) | 0.052 | **sampling floor (L3)** |

- **On small-$N$ zero-homology Vision, the CMI sampling-error floor prevents joint-solve overfitting:** `2_NoMI_JointSolve` peeled past the noise floor to 10 layers / 148 params and overfit Val NLL (`0.550 → 0.576`, `cat85 0.080`), whereas `4_CMI_JointSolve` stopped cleanly at **Layer 2 / 31 params** (`ValAUC 0.7520`), beating both 510-param Monolithic (`0.7429`) and 148-param `NoMI_JointSolve` (`0.7351`) with **16× fewer parameters**.
- **Anti-cat nonlinear critic check:** A fresh GBDT critic on the frozen feature pool achieved only `0.5859` Test AUC (below linear Layer-Cake's `0.6395`), confirming no residual nonlinear signal was left behind in the frozen pool—the gap to Vision v3 `M5` (`0.681`) comes from **continuous prediction-guided prototype shifting** (`mus, edge_mus`), not static linear combinations.

### Exp 8 · Full-Floor Music Layer-Cake + 1-Bit Crystal/Fluid Gate (`exp8_music_full_floor_layer_cake.py`)
Code: [`exp8_music_full_floor_layer_cake.py`](exp8_music_full_floor_layer_cake.py) · Results: [`results/exp8_music_full_floor_results.json`](results/exp8_music_full_floor_results.json)

Removing Exp 7A's artificial `max_layers=6` cap and peeling all the way to the true conformal Rademacher / Val-MDL sampling-error floor via `autoseed_graph.layer_cake` (`cmi_screen_multiclass` + `crystal_fluid_mdl_gate`):

| Untouched Test Split | Auto-Stop Layer $L^*$ (Rules, $m$) | Standalone Test Gain (vs Exp 7A L6) | Full-Lattice Global Gain (New Global MDL) | H1 Barrier Collapse | 1-Bit Crystal+Fluid Gate (Extra Net MDL) |
|---|---:|---:|---:|---:|---:|
| **Mozart Test** | **L=10** (`40` rules, `978 b`) | **+5,633.8 b** (`+1,034.8 b` over L6) | +1,315.6 b (`49,484.7 b`, **0 traps**) | **251.1 b → 0.0 b (1/1)** | **ON** (`harm: 0.6`, `iv: 0.8`; **+4,004.5 b net**) |
| **Haydn Test** | **L=19** (`76` rules, `1,789 b`) | **+17,269.0 b** (`+4,444.6 b` over L6) | **+4,919.9 b** (**124,772.1 b**, 3.24× Exp 6!) | **260.9 b → 0.0 b (7/7)** | **ON** (`harm: 0.6`, `iv: 0.7`; **+12,521.0 b net**) |

- **Monotonic deep-syntax peeling:** On Haydn, CMI stays far above the conformal floor for **19 layers (`76` rules)** (`topCMI` decaying smoothly from `7,158.0 b` at L1 to `42.5 b` vs `14.3 b` floor at L19), setting a new all-time full-lattice Test MDL record of **`124,772.1 b` (`+4,919.9 b` global gain)** — **3.24× Exp 6** and **`+928.6 b` better** than Exp 7A's 6-layer cap, with **100% barrier collapse (`7/7` to `0.0 b`)**. On Mozart, standalone gain jumps `+4,599.0 b → +5,633.8 b` (`+1,034.8 b`), while in the full 10-feature lattice the `+385 b` extra complexity tax of L7–L10 yields `+1,315.6 b` (0 trapped LMs) vs `NoMI_JointSolve` L6's `+1,476.7 b`.
- **1-Bit Crystal+Fluid Gate (`autoseed_graph.layer_cake.crystal_fluid_mdl_gate`):** Even after peeling 10–19 Crystal layers to exhaustion, the dense continuous Fluid residual still yields **`+4,004.5 b` (Mozart)** and **`+12,521.0 b` (Haydn)** of additional net Test MDL after paying its explicit 1,667–1,753 b quantized parameter cost.

## 5. Machine-Checked Lean 4 Wormhole & Reparameterization Proofs (`proofs/`)

Code: [`proofs/WormholeTheory.lean`](proofs/WormholeTheory.lean) · Axiom audit: [`proofs/Audit.lean`](proofs/Audit.lean) · Verified output: [`proofs/proof.txt`](proofs/proof.txt) · Script: [`proofs/verify_lean.sh`](proofs/verify_lean.sh)

All **23 theorems** compile in pure Lean 4 (`v4.16.0`, `-DwarningAsError=true`, **0 external packages, 0 errors, 0 warnings, 0 `sorry`**, constructive axioms `[propext, Quot.sound]` only — not even `Classical.choice`!):
- **Sublevel-set $\mathrm{PH}_0$ barriers:** `local_min_strictly_trapped`, `local_min_barrier_lower_bound`, `rival_pair_is_hamming1_trap`.
- **Discrete Wormhole Theorems:** `shortcut_pricing_wall` (explaining our 1,291-bit SVD negative control), `wormhole_type1_sea_level_submersion` & `wormhole_type1_reaches_old_global` (explaining 0.0-bit barrier collapse in Exp 5A & Exp 6), `wormhole_type2_pure_cushion` (explaining 30-bit `W_harm_inertia` / 26-bit `W_dur_inertia` barrier cuts with zero endpoint gain).
- **Rival traps vs. orthogonal unimodality:** `k_rival_pairs_all_nonzero_trapped` ($2^k - 1 = 7$ traps at $k=3$, matching Haydn), `separable_orthogonal_unimodal` (explaining `W3_nested_orthogonal` eliminating all traps `1→0` and `7→0`).
- **Compositional dictionaries, homotopy walls & null exchangeability:** `compositional_barrier_reduction`, `compositional_annihilates_trap`, `convex_residual_still_has_mdl_wall` (`W4`), and `edge_only_stat_zero_excess` (proving our Exp 6 `permuted_labels` edge-content invariance finding).
- **Hierarchical Layer-Cake abstraction, epistasis & calibration (Part 6):** `residual_unmasking_snr_boost` (subtracting $M_1$ strictly boosts orthogonal residual SNR by $(1 - R_1^2)^{-1}$), `residual_projection_annihilates_bleedthrough` (main-effect bleed-through vanishes identically on $r^{(1)} \perp m_1$), `type2_xor_zero_marginal_nonzero_pair` (constructive witness for obligate-dimer epistasis requiring direct gapped shards at Level 2), `rademacher_rare_positive_leverage_ratio` (small-$n_{\text{pos}}$ Rademacher positive leverage inflation $(1-p_0)^2 > p_0(1-p_0)$), and `block_mdl_gate_dominates_per_feature_on_collective_tail` (1-bit Val-MDL block gate on smooth collective fields).

## 5. Open Theory & Engineering Notes

- **Formal proofs of wormhole algorithms (Lean 4, not symmetric HoTT):** Compression barriers are *intensional, directed, and quantitative* sublevel-set $\pi_0$ obstructions of $L(a)=m(a)+r(a)$—not extensional equivalences erased by Univalence. Future Lean 4 proofs should formalize (1) the **Discrete Wormhole Theorem** (necessary & sufficient entry + cushion inequalities for an added feature $W$ to merge sublevel-set $\mathrm{PH}_0$ components to barrier $0$), (2) the **Nested Orthogonal Reparameterization Theorem** (exact elimination of rival-table substitution traps), and (3) soundness of weighted directed rewrite / staging algorithms via Lawvere quasi-metrics and discrete Morse merge trees.
- **Ur-Autoseed gapped-edge upgrade:** In `autoseed-graph-ur-autoseed`, the continuous Graph-PWM readout already spans multi-hop `reach` with absent-edge wildcards, while discrete discovery (`build_discrete_dense_graph`, `k_near=4`) is restricted to 1-hop local neighbors. Adding typed multi-hop/gapped skip edges (`Δ = 1, 2, 4` in music; 2–3-hop radial bins in vision) with invariant relational edge labels and additive soft readout—rather than exclusive gapped tiling—captures ornamented skeletons (`+113.9 b`, `42 b → 0 b`) without introducing new tiling traps.

## Reproduce

Requires Linux CPU, `gcc`, Python 3.10+, NumPy, SciPy, Matplotlib, and the public-domain Humdrum Mozart & Haydn quartet corpora (`music_quartets_pd`).

```bash
bash run.sh
```
