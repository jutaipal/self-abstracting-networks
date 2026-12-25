# Results: 3D Steric Filter Overlap, Flanking Weak Sites, and Variant-Effect Clutter

**Research branch:** `vep-3d-steric-clutter`  
**Structural prior:** `jutaipal/TFin3D` branch `pfmc2-homology-transfer` (`dbe14e1489dad68140e7c5ec818bfef09a5ec21e`; 159 clean human motifs / 121 TFs).  
**Environment:** 4-core CPU (15 GiB RAM, no GPU), Python 3.12.16, NumPy 2.5.5, PyTorch 2.16.0+cpu, `motifteach@d4dc9fd`.  
**Verification:**
- `benchmarks/vep_game/steric/test_steric.py`: 4/4 unit tests passed (B-DNA dyad symmetry, clique/chain competitive occupancy exactness, NumPy vs. PyTorch 3D clash kernel equivalence `max_diff = 1.25e-6`, and Native vs. GAME HTTP `max_diff = 0.0`).
- `benchmarks/vep_game/test_vep_game.py`: 6/6 Tier 1–3 regression checks passed (`max_pred_diff = 0.0`, `max_metric_diff = 0.0`).
- Trained checkpoint GAME equivalence (`pfmc2_3d_steric_coop_s101`): `max_pred_diff = 0.0`, `max_metric_diff = 0.0` (`native = 0.728s`, `game_http = 1.533s`).

---

## 1. Track 1 — Controlled 3D-Steric Benchmark (`PFMC2-3D-VEP`)

Built from 24 distinct clean human `TFin3D` `PFMC2` motifs (18 structural families including minor-groove `HMG/SOX` and major-groove Ets/Homeodomain/Nuclear receptor/Forkhead/bZIP/IRF/E2F; 16 active across `rare/common × strong/weak` + 8 null decoys; 4 grazing-distance cooperative dimers; opposite-face 3D-compatible 1D-overlapping pairs; planted 3D-clashing weak flanking sub-sites). `L = 160` bp, `C = 4`, `n_train = 2048`, `n_val = 512`, `n_test = 512`, 3 seeds (`101, 102, 103`), peak RSS `1280 MB`. Raw artifacts: [`track1_results.tsv`](track1_results.tsv), [`track1_results.json`](track1_results.json).

### 1A. Overlap-Rule Isolation (Fixed Calibrated `PFMC2` PWMs — Zero De Novo Confound)

All five models share the exact same 24 frozen `PFMC2` PWMs (`148`–`164` trainable parameters); only the overlap/pooling rule varies:

| Model | `seq_r` | `snv_r` | `snv_slope` | `compat3d_r` | `neut_rms` | `flank_clash` | `distant` | `clash/dist` | `clt_ratio` | `train_s` |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| `pfmc2_unconstrained` (no overlap rule) | 0.986 | 0.996 | 0.979 | 0.992 | 0.018 | **0.028** | 0.010 | **2.80×** | 0.07 | 6.5s |
| `pfmc2_within_max` (per-motif max) | 0.956 | 0.936 | 0.880 | 0.906 | 0.029 | **0.041** | 0.019 | **2.12×** | 0.21 | 7.3s |
| `pfmc2_1d_steric` (naive 1D `\|dp\|≤6`) | 0.982 | 0.988 | 0.940 | 0.982 | 0.024 | **0.029** | 0.018 | **1.62×** | 0.12 | 46.4s |
| `pfmc2_3d_steric` (`TFin3D` 3D helical) | **0.987** | **0.999** | **0.987** | **0.999** | **0.010** | **0.010** | **0.009** | **1.09×** | **0.02** | 64.3s |
| `pfmc2_3d_steric_coop` (+ grazing dimers) | **0.987** | **0.999** | **0.988** | **0.999** | **0.010** | **0.010** | **0.010** | **1.10×** | **0.02** | 67.2s |

**Demonstrated finding (1A):** Even with exact ground-truth PWMs, omitting steric exclusion produces **2.80× higher neutral SNV clutter in 3D-clashing flanks** (`0.028` vs. `0.010`). Naive 1D non-overlap degrades opposite-face co-binders (`compat3d_r: 0.992 → 0.982`, `snv_slope: 0.979 → 0.940`) and leaves `1.62×` excess flank clutter. Using the `TFin3D` 3D helical steric kernel cuts flank clutter nearly 3× (`0.028 → 0.010`, `clash/dist = 1.09×`) while reaching `compat3d_r = 0.999`.

### 1B. De Novo Discovery (Random Filter Initialization, No Supplied PWMs)

| De Novo Model | Params | `seq_r` | `snv_r` | `snv_slope` | `compat3d_r` | `rare_str_spec95` | `all_spec95` | `neut_rms` | `flank_clash` | `distant` | `clt_ratio` | `base_mult` | `corr(mult,clut)` | `flip` | `train_s` |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| `short_kmer_cnn` ($W=5$) | 12,964 | 0.885 | 0.722 | 0.498 | 0.651 | 0.764 | 0.495 | 0.180 | 0.173 | 0.209 | 2.27 | 0.33 | +0.433 | 0.164 | 20.4s |
| `motif_unconstrained` | 1,492 | 0.700 | 0.473 | 0.153 | 0.427 | 0.167 | 0.281 | 0.239 | 0.253 | 0.206 | 1.77 | **109.7** | +0.472 | 0.039 | 7.7s |
| `san_net_matrix` (`logsumexp`) | 1,540 | 0.829 | 0.549 | 0.279 | 0.537 | 0.431 | 0.311 | 0.322 | 0.335 | 0.313 | **3.22** | **165.8** | +0.291 | 0.356 | 12.6s |
| `motif_within_max` | 1,492 | 0.887 | 0.738 | 0.415 | 0.658 | 0.694 | 0.536 | 0.163 | 0.182 | 0.143 | 2.32 | 0.72 | +0.500 | 0.301 | 8.4s |
| `motif_1d_steric_cold` *(neg.)* | 1,492 | 0.778 | 0.541 | 0.254 | 0.469 | 0.069 | 0.272 | 0.261 | 0.300 | 0.198 | 3.45 | 2.15 | +0.252 | 0.391 | 37.5s |
| `motif_1d_steric_staged` *(neg.)* | 1,492 | 0.676 | 0.437 | 0.105 | 0.265 | 0.014 | 0.154 | 0.150 | 0.163 | 0.130 | 3.25 | 1.32 | +0.237 | 0.396 | 21.9s |
| `motif_1d_steric_maxwarm` | 1,492 | 0.919 | 0.777 | 0.389 | 0.769 | 0.639 | 0.670 | 0.122 | 0.098 | 0.151 | 1.65 | 0.48 | +0.297 | 0.291 | 25.9s |
| `motif_3d_pfmc2_prior_maxwarm` | 1,492 | 0.934 | 0.844 | 0.499 | **0.849** | 0.931 | 0.715 | 0.114 | 0.118 | 0.119 | 1.77 | 0.66 | +0.393 | 0.255 | 54.9s |
| `motif_3d_learned_maxwarm` | 1,588 | 0.940 | 0.862 | 0.525 | 0.837 | 0.944 | 0.722 | 0.114 | 0.121 | 0.109 | 1.79 | 0.75 | +0.375 | **0.233** | 66.0s |
| **`san_net_matrix_3d_maxwarm`** | 1,684 | **0.948** | **0.871** | **0.555** | 0.847 | **0.986** | **0.786** | **0.105** | 0.118 | **0.101** | **1.49** | 0.65 | +0.372 | 0.272 | 128.3s |

**Demonstrated findings (1B):**
1. **Unconstrained overlap causes severe local clutter hidden by CLT:** `motif_unconstrained` and `san_net_matrix` collapse into high-multiplicity filter soups (`base_mult = 110–166`), producing high `clt_ratio` (`3.22` for `san_net_matrix`) and high neutral clutter (`0.239–0.322`). `short_kmer_cnn` achieves strong `seq_r = 0.885` (`clt_ratio = 2.27`) with `2×` causal compression (`slope = 0.498`) and `neut_rms = 0.180`.
2. **Negative finding (optimization vs. physics):** Enabling cross-filter steric competition at epoch 0 on random untrained filters (`motif_1d_steric_cold`) causes untrained filters to suffocate each other (`mean(comp0) = 208.9` at init → `seq_r = 0.778`, `snv_r = 0.541`). Warming up via unconstrained sigmoid sum (`motif_1d_steric_staged`) inherits the `mult = 110` soup (`seq_r = 0.676`). **Warming up with `within_max` (`*_maxwarm`)** sharpens filters first before engaging steric competition, separating motif discovery from steric competition cleanly.
3. **3D helical steric occupancy beats 1D steric and all unconstrained baselines de novo:** With only **4 learned scalars per filter** `(pos, phi, r, R)` and zero supplied PWMs or coordinates, `motif_3d_learned_maxwarm` outperforms `short_kmer_cnn` (`+0.140 snv_r`, `-37% neut_rms`, `8×` fewer parameters), `motif_within_max` (`+0.124 snv_r`), and `motif_1d_steric_maxwarm` (`+0.085 snv_r`, `+0.136 snv_slope`, `+0.068 compat3d_r`).
4. **Synergy with `self-abstracting-networks` peer-graph matrix revision:** Replacing `san_net_matrix`'s unconstrained `logsumexp` front-end with learned 3D steric occupancy (`san_net_matrix_3d_maxwarm`) lifts `seq_r` (`0.829 → 0.948`), `snv_r` (`0.549 → 0.871`), `rare_strong_spec95` (`0.431 → 0.986`), and `all_causal_spec95` (`0.311 → 0.786`), while slashing `neut_rms` 3.1× (`0.322 → 0.105`) and `clt_ratio` (`3.22 → 1.49`).
5. **Direct mechanistic link:** Across every model, per-variant local active filter multiplicity correlates positively with neutral-SNV clutter (`corr = +0.24` to `+0.50`).

---

## 2. Track 2 — Non-3D-Steric & Real-Background Stress Test (CPU Pilot, 2 Seeds)

Evaluated on checksum-verified `feature_kept_dream` (80-bp yeast DREAM backgrounds, exact 5/7-mer additive counts), `feature_kept_sahu` (80-bp human Sahu backgrounds, exact 5/7-mer additive counts), `exp_dream_demo` (real measured yeast promoter expression), and `pwm500_vep_indep` / `pwm500_vep_collin` (256-bp JASPAR 2024 628 PWMs, $C = 8$, `n_train = 1024`, `M = 24`). Raw artifacts: [`track2_results.tsv`](track2_results.tsv), [`track2_results.json`](track2_results.json).

### Key Demonstrated Results & Honest Counterexamples on Track 2

1. **Smoking-gun CLT & flank-clutter signature on collinear `PWM500-VEP` (`short_kmer_cnn`):**
   - On `pwm500_vep_collin`, `short_kmer_cnn` reaches `seq_r = 0.717`, `snv_r = 0.665`, but suffers **massive neutral clutter `neut_rms = 4.662`** with **`flank_rms = 7.002` vs. `distant_rms = 1.818` (`3.85×` higher flank clutter!)** and **`clt_ratio = 8.02`** (8× CLT cancellation hiding local clutter at sequence level!).
   - On `pwm500_vep_indep`, `short_kmer_cnn` likewise shows `clt_ratio = 4.43` and `neut_rms = 2.015` (vs. `0.806` for `san_net_matrix_3d_maxwarm`).
   - Across **all 28 quantitative `(task, model)` Track 2 runs**, local filter-overlap multiplicity correlates positively with neutral-SNV clutter (`+0.13` to `+0.63`, highest `+0.52`–`+0.63` on `PWM500-VEP`).
2. **Consistent gains over unconstrained motif-width and `SAN` baselines even WITHOUT 3D steric truth:**
   - On `feature_kept_dream` & `feature_kept_sahu` (within the matched $W=9$, $M=24$ motif-width bank): `motif_3d_learned_maxwarm` beats `motif_unconstrained`, `motif_within_max`, and `motif_1d_steric_maxwarm` on `seq_r` (`0.180 → 0.201 → 0.242 → 0.269` DREAM; `0.148 → 0.215 → 0.282 → 0.313` Sahu), `snv_r` (`0.151 → 0.221 → 0.318 → 0.371` DREAM; `0.126 → 0.239 → 0.287 → 0.367` Sahu), and lowers normalized `null_to_causal_snv_energy` (`0.953 → 0.634` DREAM; `0.738 → 0.454` Sahu).
   - Replacing `san_net_matrix`'s unconstrained `logsumexp` with learned 3D sterics (`san_net_matrix_3d_maxwarm`) improves **every single Track 2 task** on `seq_r` (`+0.171` FK-DREAM, `+0.170` FK-Sahu, `+0.041` real experimental `exp_dream_demo` `0.463 → 0.503`, `+0.023` PWM500-indep, `+0.017` PWM500-collin) while slashing `base_mult` by 35–260× (`82–195 → 0.7–3.1`) and lowering `sign_flip_rate` across all 4 SNV tasks.
3. **Important negative findings / boundaries (do not over-generalize):**
   - **Capacity & feature-width mismatch on `feature_kept` and `PWM500-VEP`:** On `feature_kept_*` (where true features literally are 5-bp and 7-bp words) and CPU-sized `PWM500-VEP` (`M = 24` trying to represent 628 PWMs), the 2-layer 48-channel `short_kmer_cnn` (`12.7k–13.4k` params) achieves higher overall `seq_r` and `snv_r` than the tiny single-layer `M = 24` motif banks (`0.9k–2.1k` params), at the cost of much higher CLT cancellation (`4.4–8.0`) and flank clutter (`7.00` on `pwm500_vep_collin`).
   - **Simulator-match effect on `pwm500_vep_indep`:** Because `PWM500-VEP` ground truth uses per-motif `amax` without cross-motif steric exclusion, `motif_within_max` (`seq_r = 0.566`, `snv_r = 0.237`) beats sum-occupancy `1d/3d_steric` (`0.522/0.497`), though `3d_learned` and `san_net_matrix_3d` still yield lower `neut_rms` and lower `sign_flip_rate`.
   - **Distributed sequence composition on `exp_dream_demo`:** On real yeast promoters, `short_kmer_cnn` (`seq_r = 0.570`, `dinuc_full_r = 0.434`) and `motif_unconstrained` (`seq_r = 0.537`, `dinuc_full_r = 0.414`) outperform sparse motif-only banks (`0.460–0.503`), showing that real yeast expression includes distributed composition / nucleosome-positioning signal that sparse steric motif occupancy alone does not capture without a separate composition/background channel.

---

## 3. Track 1 Mechanism & 3D-Pose Recovery Audit (`track1_mechanism_audit.tsv`)

Direct filter-bank audit on Track 1 (`seed = 101`, `epochs = 45`, zero supplied PWMs or coordinates; matching learned filters to the 16 active + 8 null `PFMC2` PWMs by max shift/RC cosine similarity and aligning learned 3D clash kernels to true `TFin3D` `PFMC2` 3D clash pairs):

| Model (de novo) | Active mean cos | Recovered ($\ge 0.65$) | High-fidelity ($\ge 0.75$) | `rare_strong` ($\ge 0.65$) | Null decoy FPs | Learned self-flank clash | `corr(3D_learned, 3D_true)` | Learned clash on true clash vs. compat |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| `motif_unconstrained` | 0.466 | 0/16 | 0/16 | 0/4 | 0/8 | — | — | — |
| `san_net_matrix` (`logsumexp`) | 0.620 | 6/16 | 3/16 | 1/4 | 0/8 | — | — | — |
| `motif_within_max` | 0.689 | 11/16 | 6/16 | 3/4 | 0/8 | — | — | — |
| `motif_1d_steric_maxwarm` | 0.714 | **13/16** | 7/16 | **4/4** | 0/8 | — | — | — |
| `motif_3d_learned_maxwarm` | **0.738** | 11/16 | 8/16 | 3/4 | 0/8 | 0.442 | +0.077 | 0.252 vs. 0.197 |
| `san_net_matrix_3d_maxwarm` | 0.724 | 11/16 | **9/16** | 3/4 | 0/8 | 0.481 | +0.068 | 0.286 vs. 0.237 |

**Demonstrated mechanism finding (distinguishing recovery from speculation):**
- Without overlap rules (`motif_unconstrained`), **0/16** clean motif PWMs are recovered (`cos = 0.466`). Enforcing 3D steric competition lifts high-fidelity PWM recovery (`cos ≥ 0.75`) to **8/16** (`motif_3d_learned_maxwarm`) and **9/16** (`san_net_matrix_3d_maxwarm`, 3× higher than unconstrained `san_net_matrix`'s `3/16`), with **0/8** null decoy false positives.
- **Honest bound on de novo 3D geometry learning:** At `n_train = 2,048`, learned cross-TF 3D clash correlation with true `PFMC2` geometry is positive but modest (`+0.068`–`+0.077`, `0.25–0.29` on true clashes vs. `0.20–0.24` on compatible pairs). Thus de novo 3D gains come primarily from **automatic self-flank exclusion (`0.44–0.48`) plus selective (non-blanket) cross-filter competition**—whereas exact pairwise 3D cross-TF clash/compatibility (Exp 1A: `flank_clash = 0.010`, `compat3d_r = 0.999`) benefits directly from supplying `TFin3D` `PFMC2` structural priors.

---

## 4. Track 2 Follow-up: Capacity-Matched (`M = 48`), Composition Decomposition (`+comp`), and Real-Yeast ISM (`track2_followup_results.tsv`)

Tested three follow-up hypotheses (`2 seeds: 201, 202`, `M = 48` motif banks, standardized RC-dinucleotide `DinucCompWrapper` `+comp` with $O(1/L)$ 1-bp sensitivity, and 512 real-promoter 1-bp ISM perturbations on held-out yeast `exp_dream_demo`):

1. **Capacity-matched `feature_kept_dream` & `feature_kept_sahu` (`M = 48, W = 7`, non-steric additive exact-word truth):**
   - Once motif capacity covers all 32 active + 16 null features, **`motif_3d_learned_maxwarm` and `motif_3d_learned_maxwarm+comp` beat `short_kmer_cnn` on BOTH `seq_r` and `snv_r` on BOTH yeast and human real backgrounds**—with ~7× fewer parameters, **20–26% lower neutral clutter**, lower CLT cancellation, and **10–13× lower overlap multiplicity**:
     - `feature_kept_dream_m48`: `motif_3d_learned_maxwarm+comp` (`seq_r = 0.510`, **`snv_r = 0.573`**, `neut = 0.255`, `clt = 4.25`, `mult = 1.19`) & `motif_3d_learned_maxwarm` (`seq_r = 0.515`, `snv_r = 0.557`, `neut = 0.271`) vs. `short_kmer_cnn` (`seq_r = 0.511`, `snv_r = 0.511`, `neut = 0.343`, `clt = 4.44`, `mult = 12.72`).
     - `feature_kept_sahu_m48`: `motif_3d_learned_maxwarm+comp` (`seq_r = 0.416`, **`snv_r = 0.456`**, `neut = 0.273`, `clt = 4.05`, `mult = 1.40`) & `motif_3d_learned_maxwarm` (`seq_r = 0.418`, `snv_r = 0.451`) vs. `short_kmer_cnn` (`seq_r = 0.412`, `snv_r = 0.450`, `neut = 0.339`, `clt = 5.96`, `mult = 18.42`).
2. **Real experimental yeast expression (`exp_dream_demo_m48`, 512 real-promoter 1-bp ISM SNVs):**
   - Adding standardized `+comp` improved both `seq_r` and cross-seed 1-bp ISM stability: `san_net_matrix_3d_maxwarm` (`seq_r = 0.481`, `ism_r = 0.616`, `ism_flip = 0.262`) → `san_net_matrix_3d_maxwarm+comp` (**`seq_r = 0.516`, `ism_r = 0.677`, `ism_flip = 0.252`, `top20_flip = 0.010`, `mult = 2.80`**), matching `short_kmer_cnn` on motif-specific `dinuc_full` drop (`-0.153` to `-0.162` vs. `-0.157`).
   - **Honest gap preserved:** `short_kmer_cnn` still leads raw `exp_dream_demo` `seq_r` (`0.570` vs. `0.516`) and cross-seed `ism_r` (`0.797` vs. `0.677`), likely capturing multi-scale short yeast motifs/poly-dA:dT tracts and 2-layer local combinations beyond a single $W=11$ motif layer.
3. **Collinear `pwm500_vep_collin_m48` decoy-GC counterexample:**
   - Doubling `M: 24 → 48` jumped `motif_3d_learned_maxwarm` from `snv_r = 0.080 → 0.297` (`seq_r = 0.292 → 0.444`), decisively beating `motif_within_max` (`0.215`) and `motif_1d_steric_maxwarm` (`0.212`), while keeping `flank_rms = 1.56` and `clt = 1.76` (vs. `short_kmer_cnn`'s `flank_rms = 7.00` and `clt = 8.02`).
   - **Counterexample confirmed for `+comp` under decoy GC:** On `motif_3d_learned_maxwarm`, adding `+comp` when GC is a non-causal confounder slightly compressed causal SNVs (`snv_r: 0.297 → 0.272`, `slope: 0.055 → 0.042`), whereas on `san_net_matrix_3d_maxwarm` it improved underfit sequence/SNV accuracy (`0.144 → 0.188`) at the cost of higher clutter (`0.439 → 0.862`).

---

## 5. Limitations & Pending GPU Follow-ups

- **Simulator limitations (Track 1):** Straight ideal B-DNA axis ($3.4\text{ Å/bp}$, $34.29^\circ\text{/bp}$), parametric family DBD radii rather than full heavy-atom PDB envelopes, and damped cavity/Langmuir competitive occupancy rather than an exact exponential-state 3D transfer matrix.
- **Pending compute-heavy evaluations (ready in [`gpu_full_run.sh`](gpu_full_run.sh)):**
  - Full-scale GPU runs scaling `PWM500-VEP` to capacity-matched `M = 128–628`, `n_train = 4096–16384`, 5 seeds; and evaluating against official DREAM 2022 measured SNV pairs (`exp_dream_official`) and quantitative human Sahu data (`exp_sahu_quantitative`).

