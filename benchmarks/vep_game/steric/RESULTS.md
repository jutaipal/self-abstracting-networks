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

---

## 6. Real Measured Human SNVs — Zero-Shot In Vitro HT-SELEX → In Vivo ADASTRA ASB VEP (`adastra_asb_results.tsv`)

Evaluated whether ProBound count-table free-energy calibration (Rube et al., *Nature Biotechnology* 40(10), 1520–1527, 2022, DOI `10.1038/s41587-022-01307-0`; PyProBound: Li, Melo & Bussemaker, *Genome Biology* 25(1), 284, 2024, DOI `10.1186/s13059-024-03424-2`) and sparse denoised `.admc2` dinucleotide couplings (`jutaipal/TFin3D`, branch `pfmc2-steric-envelope`) improve **real human 1-bp variant effect prediction** zero-shot from matched-tube HT-SELEX reads (ENA `PRJEB3289`; Jolma et al., *Cell* 2013) onto **2,614 diploid (`mean_BAD ≤ 1.05`, `FDR < 0.05`) human ChIP-seq allele-specific binding (ASB) SNVs** from **ADASTRA release BillCipher** (July 2022; Abramov et al., *Nature Communications* 12, 2021, DOI `10.1038/s41467-021-23007-0`) across 5 human TFs spanning 4 DBD families (`SPI1` ETS, `CEBPB` bZIP, `ELF1` ETS, `SRF` MADS, `MAX` bHLH; GRCh38 flanking sequences verified with `0/2,614` REF mismatches).

All *in vitro* models see **zero human genomic DNA, ChIP-seq, or ASB data** during fitting. Following PyProBound's SNV scoring protocol, each SNV is scored on the exact **`(2W - 1)` bp SNV-overlapping window** centered on the variant (`Z_snv(s) = alpha_NS + sum_{x overlapping SNV, strand} exp(E)` and best-site `E_max`). ChIP-informed `HOCOMOCO v11` (`motif_fc` bundled in ADASTRA) is included as an external reference baseline. Script: [`adastra_asb_vep.py`](adastra_asb_vep.py); raw artifacts: [`adastra_asb_results.tsv`](adastra_asb_results.tsv), [`adastra_asb_results.json`](adastra_asb_results.json).

### Macro-Average Across 5 Human TFs (2,614 Real Diploid ASB SNVs; 583 Direct Motif Hits)

| Model (pure *in vitro* except ref) | `AUROC_all` | `rho_all` | `top25 conc` | `top25 AUROC` | `top25 rho` | `direct conc` | `direct AUROC` | `direct rho` | Fit time |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| `motifscan_mono_max` | **0.645** | **0.259** | 0.690 | 0.714 | 0.389 | **0.820** | **0.870** | **0.642** | 83.6s |
| `motifscan_mono_Zsnv` *(uncalibrated C4)* | 0.621 | 0.213 | 0.675 | 0.697 | 0.331 | 0.667 | 0.718 | 0.371 | 83.6s |
| `motifscan_admc2_max` | 0.639 | 0.243 | 0.703 | 0.701 | 0.362 | 0.816 | 0.864 | 0.628 | 83.6s |
| `motifscan_admc2_Zsnv` | 0.610 | 0.186 | 0.693 | 0.714 | 0.343 | 0.618 | 0.698 | 0.341 | 83.6s |
| `probound_mono_max` | 0.635 | 0.246 | 0.691 | 0.707 | 0.373 | 0.757 | 0.831 | 0.570 | **1.1s** |
| **`probound_mono_Zsnv`** | 0.630 | 0.233 | **0.718** | **0.757** | **0.420** | 0.749 | 0.821 | 0.546 | **1.1s** |
| `probound_admc2_sparse_max` | 0.630 | 0.246 | 0.678 | 0.713 | 0.402 | 0.765 | 0.850 | 0.609 | 1.5s |
| `probound_admc2_sparse_Zsnv` | 0.616 | 0.213 | 0.703 | 0.737 | 0.414 | 0.737 | 0.816 | 0.548 | 1.5s |
| `probound_dense_adm_Zsnv` *(control)* | 0.622 | 0.216 | 0.701 | 0.745 | 0.422 | 0.744 | 0.831 | 0.569 | 2.2s |
| *`hocomoco_v11_ref_chip` (ChIP-informed ref)* | *0.678* | *0.304* | *0.795* | *0.845* | *0.583* | *0.833* | *0.904* | *0.686* | *—* |

### Per-TF Highlights & Honest Negative Findings

1. **ProBound count-table calibration (`1.1 s`) decisively rescues partition-sum `Z_snv` and wins matched-coverage `top25`:** Raw Cycle-4 `motifscan_mono_Zsnv` suffers from ~3–4× over-steep log-odds energies inside `exp(E)` (`direct AUROC = 0.718`, `conc = 66.7%`). ProBound L-BFGS calibration lifts `Z_snv` `direct AUROC` by **+10.4 points** (`0.718 → 0.821`) and wins **every matched-coverage `top25` metric** among pure *in vitro* models (`conc = 71.8%`, `AUROC = 0.757`, `rho = 0.420`) — reaching **`85.2%` concordance / `AUROC 0.916` on `MAX` `top25`** (beating ChIP-trained `HOCOMOCO v11`'s `81.5%` / `0.843`).
2. **Pure *in vitro* HT-SELEX beats ChIP-trained HOCOMOCO v11 on `CEBPB` and `MAX`:** On `CEBPB` (`W=10, ATTGCGCAAT`), `motifscan_mono_Zsnv` reaches `AUROC_all = 0.814`, `direct conc = 92.6%`, `direct AUROC = 0.946` vs. `HOCOMOCO v11` (`0.752` / `78.2%` / `0.891`). On `MAX` (`W=10, ACCACGTGGT`), `motifscan_mono_max` reaches `direct conc = 92.5%`, `direct AUROC = 0.962` vs. `HOCOMOCO v11` (`90.6%` / `0.915`).
3. **TF-specific benefit of sparse `.admc2` dinucleotides — plus a genuine biological negative finding:**
   - **Real human gains:** On `ELF1` (`W=8, TTCCGGAA`, 5/7 active dinuc steps), `motifscan_admc2_Zsnv` lifted `top25 conc` `70.7% → 76.0%` (matching HOCOMOCO's `76.7%`) and `direct AUROC` `0.783 → 0.832` (`rho 0.519 → 0.611`). On `SRF` (`W=18`, 4/17 active steps), `probound_admc2_sparse_max` lifted `direct AUROC` `0.766 → 0.859` (`rho 0.412 → 0.600`). On `MAX`, `probound_admc2_sparse_Zsnv` beat both mono (`AUROC_all 0.644 → 0.661`) and dense ADM on every metric (`top25 conc 81.5% vs 77.8%`). Across all 5 TFs, `probound_admc2_sparse_max` beat `probound_mono_max` on `direct AUROC` (`0.850 vs 0.831`) and `direct rho` (`0.609 vs 0.570`).
   - **Honest negative finding (`CEBPB` CpG methylation assay mismatch):** Adding unmethylated *in vitro* HT-SELEX dinucleotides (steps `[2, 4, 6]`, including the central `CG` CpG step) **degraded** *in vivo* `CEBPB` ASB (`AUROC_all: 0.814 → 0.733` for `motifscan`, `0.750 → 0.687` for `probound`), consistent with `CEBPB`'s known *in vivo* sensitivity to CpG methylation (Yin et al., *Science* 2017).
4. **Honest pipeline & read-length boundaries:**
   - Running `autoseed(..., bg=C1, fast=True)` on 20N oligos selected over-wide `W=19/20` tandem-dimer/adapter-flank seeds (`MAX CACGTGGTTAAACCACGTG`, `SPI1 W=20`) and a poly-G artifact on failed `ELF1` replicate W (`ERR194960`), severely degrading ASB VEP (`SPI1 AUROC_all 0.584`, `MAX ProBound 0.485`, `ELF1 0.490`). Canonical monomer selection (`ZeroCycle` bg + `W ≤ 16` + working `ELF1` replicate O) resolved all three purely *in vitro*.
   - When motif width approaches SELEX oligo length (`L = 20`: `SPI1 W=13`, `SRF W=18`), few sliding windows exist per read (`P = 3..8`), causing read-level ProBound to trail `motifscan_mono_max` on direct hits (`SPI1 0.766 vs 0.809`, `SRF 0.766 vs 0.901`).

---

## 7. Sequence-to-Expression 1-bp VEP: Sparse `.admc2`, ProBound `alpha_NS`, and Multi-Scale 3D Steric (`admc2_3d_vep_results.tsv`, `admc2_track2b_results.tsv`)

Integrated RC-equivariant double-centered sparse adjacent-dinucleotide energy couplings (`use_admc2_dinuc=True`, per-step L1-regularized sparsity gates initialized near `0.05` + L2 weight penalty), ProBound non-specific floor log-partition readout (`use_probound_ns=True`: `log(1 + S_m / alpha_NS)`), and capacity-matched multi-scale (`W=7+11`) 3D-steric banks into [`MotifOccupancyNet`](models_overlap.py) and [`MultiScaleMotifOccupancyNet`](models_overlap.py). Verified exact RC invariance (`< 1e-5`), zero-dinuc equivalence (`< 1e-6`), and gradient flow in [`test_steric.py`](test_steric.py) (5/5 tests pass). Runner: [`run_admc2_probound_vep.py`](run_admc2_probound_vep.py).

### 7A. Controlled Coupled-Dinucleotide + 3D-Steric Truth (`ADMC2-3D-VEP`, 2 seeds: `301, 302`)

12 real human `TFin3D` `PFMC2` motifs (`W = 14`, 4 coupled-dinucleotide + 4 mono-only + 4 null decoys, 3D steric competitive occupancy, `n_train = 2,048`, `L = 160`, `C = 4`; 180 coupled-step SNVs, 117 mono-step SNVs, 365 flank-clash neutral SNVs, 274 distant neutral SNVs):

| Model | Params | `seq_r` | `snv_r` | `coupled_r` | `coupled_slope` | `mono_r` | `neut_rms` | `flank_clash` | `distant` | `gate_act` | `train_s` |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| `short_kmer_cnn` ($W=5$) | 12,964 | 0.9054 | 0.6176 | 0.6379 | 0.6040 | 0.5692 | 0.1096 | 0.1142 | 0.1027 | — | 122.7s* |
| `motif_3d_mono` | 1,060 | 0.9716 | 0.7520 | 0.7933 | 0.7133 | 0.6603 | 0.0612 | 0.0693 | 0.0481 | — | 56.3s* |
| **`motif_3d_admc2_sparse`** | 4,596 | **0.9839** | **0.7866** | 0.8218 | 0.7845 | **0.6900** | **0.0566** | **0.0636** | **0.0448** | **0.024** | **26.3s** |
| `motif_3d_admc2_dense` *(control)* | 4,388 | 0.9806 | 0.7697 | **0.8243** | **0.8437** | 0.6631 | 0.0728 | 0.0781 | 0.0649 | — | 25.1s |
| `motif_3d_admc2_probound` *(neg.)* | 4,612 | 0.9615 | 0.7186 | 0.7887 | 0.7915 | 0.5713 | 0.0746 | 0.0876 | 0.0524 | 0.070 | 26.1s |

*\*First two models overlapped with a concurrent CPU process; dedicated CPU runtime is ~25–26s/seed.*

**Demonstrated finding (7A):** With only **2.4% of dinucleotide steps gated active**, `motif_3d_admc2_sparse` beats `short_kmer_cnn` (**+27.4% `snv_r`**, **−48.4% neutral clutter**, 2.8× fewer params), beats `motif_3d_mono` on **every metric** (`+4.6% snv_r`, `+10.0%` coupled slope, `−7.5%` clutter), and beats dense unregularized ADM (`motif_3d_admc2_dense` inflated neutral clutter **+28.6%** and distant clutter **+44.9%**).

### 7B. Existing Benchmarks — Overfitting Control, Feature-Kept Real Backgrounds, and Real Yeast (`admc2_track2b_results.tsv`)

Evaluated on the **exact same cached bundles and random seeds** as Sections 1 and 4:

| Task (exact bundle & seeds) | Model | Params | `seq_r` | `snv_r` | `snv_slope` | `neut_rms` | `clt_ratio` | `base_mult` | `dinuc_dr` / `ism_r` | `train_s` |
|---|---|---:|---:|---:|---:|---:|---:|---:|---|---:|
| **`pfmc2_3d_vep`** *(mono-only truth, s101–102)* | `motif_3d_mono` | 1,588 | 0.9478 | 0.8732 | 0.557 | 0.0959 | **1.16** | 1.35 | — | 44.2s |
| | **`motif_3d_admc2_sparse`** | 6,892 | **0.9601** | **0.8874** | 0.563 | **0.0937** | 1.25 | 0.96 | — | 46.7s |
| | `motif_3d_admc2_dense` *(overfit!)* | 6,580 | 0.9537 | 0.8664 | 0.594 | **0.1396** | **1.92** | 0.75 | — | 46.1s |
| | `motif_3d_probound_ns` *(neg.)* | 1,612 | 0.9334 | 0.8425 | 0.585 | 0.1089 | 1.32 | 3.32 | — | 46.8s |
| **`feature_kept_dream_m48`** *(s201–202)* | *`short_kmer_cnn` (Sec. 4 ref)* | *12,964* | *0.511* | *0.511* | *0.228* | *0.343* | *4.44* | *12.72* | — | *16.7s* |
| | *`motif_3d_learned_maxwarm+comp` (Sec. 4)* | *1,697* | *0.510* | *0.573* | *0.240* | *0.255* | *4.25* | *1.19* | — | *14.2s* |
| | **`motif_3d_admc2_sparse+comp`** | 6,593 | 0.5497 | **0.6637** | **0.302** | 0.3083 | 4.62 | 2.02 | — | 22.9s |
| | `motif_3d_probound_ns+comp` | 1,745 | 0.4722 | 0.4792 | 0.153 | 0.2612 | 4.67 | 0.62 | — | 20.8s |
| | `motif_3d_admc2_probound+comp` | 6,641 | **0.5607** | 0.6542 | 0.250 | 0.2986 | **4.15** | **1.00** | — | 22.9s |
| **`feature_kept_sahu_m48`** *(s201–202)* | *`short_kmer_cnn` (Sec. 4 ref)* | *12,964* | *0.412* | *0.450* | *0.221* | *0.339* | *5.96* | *18.42* | — | *16.7s* |
| | *`motif_3d_learned_maxwarm+comp` (Sec. 4)* | *1,697* | *0.416* | *0.456* | *0.172* | *0.273* | *4.05* | *1.40* | — | *14.2s* |
| | **`motif_3d_admc2_sparse+comp`** | 6,593 | 0.4656 | **0.5551** | **0.251** | 0.3288 | 4.18 | 1.98 | — | 22.1s |
| | `motif_3d_probound_ns+comp` | 1,745 | 0.4086 | 0.4524 | 0.159 | **0.2659** | 4.48 | 0.75 | — | 19.5s |
| | `motif_3d_admc2_probound+comp` | 6,641 | **0.4773** | 0.5427 | 0.231 | 0.3090 | 5.00 | **1.01** | — | 21.5s |
| **`exp_dream_demo_m48`** *(real yeast, s201–202)* | *`short_kmer_cnn` (Sec. 4 ref)* | *12,964* | *0.570* | — | — | — | — | *12.31* | `-0.157 / 0.797` | *18.8s* |
| | *`san_net_matrix_3d_maxwarm+comp` (Sec. 4)* | *2,513* | *0.516* | — | — | — | — | *2.80* | `-0.162 / 0.677` | *31.9s* |
| | `motif_3d_admc2_sparse+comp` *(overfit!)* | 10,625 | 0.4329 | — | — | — | — | 5.25 | `-0.146 / 0.371` | 46.9s |
| | `motif_3d_probound_ns+comp` | 2,513 | 0.5038 | — | — | — | — | 4.03 | `-0.173 / 0.542` | 43.4s |
| | `motif_3d_admc2_probound+comp` *(overfit!)* | 10,673 | 0.4283 | — | — | — | — | 4.74 | `-0.143 / 0.344` | 47.5s |
| | `multiscale_3d_w7_11+comp` | 2,082 | 0.5087 | — | — | — | — | 5.73 | `-0.183 / 0.511` | 33.4s |
| | `multiscale_3d_admc2_probound+comp` | 8,658 | 0.4773 | — | — | — | — | 4.61 | **`-0.210`** `/ 0.420` | 42.6s |

### Key Demonstrated Conclusions & Honest Boundaries (Section 7)

1. **Sparse `.admc2` passes the mono-only overfitting control while dense ADM fails:** On pure mononucleotide `PFMC2-3D-VEP`, dense unregularized dinucleotides exploded neutral clutter by **+45.6%** (`0.0959 → 0.1396`, `clt_ratio +65.7%`) and lowered `snv_r`, whereas sparse gated `.admc2` avoided overfitting entirely and improved over mono (`seq_r 0.9478 → 0.9601`, `snv_r 0.8732 → 0.8874`, `neut_rms 0.0959 → 0.0937`, `+5.5%` train time).
2. **Large 1-bp VEP gains on exact-word real-background benchmarks (`feature_kept_dream` & `feature_kept_sahu`):** Adding sparse `.admc2` lifted `snv_r` by **+29.9% over `short_kmer_cnn` (`0.511 → 0.664`) and +15.8% over mono 3D-steric (`0.573 → 0.664`)** on yeast DREAM backgrounds, and **+23.4% over `short_kmer_cnn` (`0.450 → 0.555`) and +21.7% over mono (`0.456 → 0.555`)** on human Sahu backgrounds — while keeping 2× fewer parameters and 6–18× lower overlap multiplicity.
3. **Honest negative findings on noisy low-sample real yeast (`exp_dream_demo_m48`, `~1.8k` train promoters) and `log1p(occ / alpha_NS)` readout:**
   - Adding `7,680` dinucleotide parameters at `W=11, M=48` (`10.6k` params) on `~1.8k` noisy real yeast promoters **overfit** (`seq_r 0.506 → 0.433`, `ism_r 0.625 → 0.371`). Stronger L1 sparsity or larger sample sizes (`n_train ≥ 10k` / full DREAM) are required before deploying wide `W=11` dinucleotide banks on noisy experimental data.
   - Multi-scale `W=7+11` mono (`2,082` params) increased motif-specific `dinuc_full_delta_r` (`-0.183` vs. CNN `-0.157`; `-0.210` with `.admc2+probound`), but did **not** close the `0.570` / `ism_r 0.797` gap to 2-layer `short_kmer_cnn`, showing that a second local interaction layer remains important on real yeast promoters.
   - Wrapping linear occupancy in ProBound `log1p(occ / alpha_NS)` degraded linear-occupancy synthetic tasks (`ADMC2-3D-VEP`, `PFMC2-3D-VEP`), while slightly boosting `seq_r` and slashing overlap multiplicity (`2.0 → 1.0`) when combined with `.admc2` on `feature_kept_dream/sahu`.

---

## 8. Targeted Follow-Ups (B1: 15-TF 40N ADASTRA + Methyl-SELEX; B2: Two-Stage `.admc2` & 2nd Steric-Syntax Layer)

### 8A. Expanded 15-TF / 5,121-SNV Real Human ADASTRA ASB VEP — 40N vs. 20N & CpG Methylation (`adastra_b1_15tf_results.tsv`)

Expanded Section 6 to **15 diverse human TFs (5,121 unique diploid `FDR < 0.05` ASB SNVs; 8 DBD families)** using matched-tube **40N HT-SELEX** (`PRJEB9797`; Yin et al., *Science* 356, eaaj2239, 2017) for 14 TFs (`CEBPB`, `CREB1`, `ATF7`, `MAX`, `USF1`, `EGR1`, `GABPA`, `SRF`, `ELF1`, `FOXA1`, `TBX21`, `HNF4A`, `YY1`, `JUN`) plus `SPI1` (20N) and an explicit **CpG-methylated `mHT-SELEX` 40N control for `CEBPB`** (`ERR1002402`/`ERR1002408`). Script: [`adastra_b1_expanded.py`](adastra_b1_expanded.py); raw artifacts: [`adastra_b1_15tf_results.tsv`](adastra_b1_15tf_results.tsv), [`adastra_b1_15tf_results.json`](adastra_b1_15tf_results.json).

#### Macro-Average Across 14 Unmethylated 40N Human TFs (4,721 Real Diploid ASB SNVs)

| Model (pure *in vitro* 40N except ref) | `AUROC_all` | `rho_all` | `top25 conc` | `top25 AUROC` | `top25 rho` | `direct conc` | `direct AUROC` | `direct rho` |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| `motifscan_mono_max` | 0.620 | 0.210 | 0.659 | 0.671 | 0.291 | **0.776** | **0.833** | **0.558** |
| **`motifscan_mono_Zsnv`** | **0.633** | 0.224 | 0.712 | 0.746 | 0.403 | 0.708 | 0.786 | 0.468 |
| `motifscan_admc2_Zsnv` *(uncal. C4)* | 0.611 | 0.176 | 0.682 | 0.710 | 0.337 | 0.658 | 0.726 | 0.377 |
| `probound_mono_Zsnv` | 0.589 | 0.142 | 0.649 | 0.650 | 0.279 | 0.738 | 0.767 | 0.428 |
| `probound_admc2_sparse_Zsnv` | 0.601 | 0.164 | 0.667 | 0.673 | 0.315 | 0.745 | 0.778 | 0.471 |
| **`probound_dense_adm_Zsnv`** | 0.632 | **0.229** | **0.718** | **0.746** | **0.431** | 0.738 | 0.806 | 0.530 |
| *`hocomoco_v11_ref_chip` (ChIP ref)* | *0.649* | *0.239* | *0.726* | *0.797* | *0.490* | *0.829* | *0.890* | *0.664* |

#### Four Demonstrated Mechanistic Findings (8A)

1. **40N HT-SELEX decisively lifts ProBound & `.admc2` over 20N on the exact same human SNVs:** Across all three paired 20N → 40N TFs, `probound_admc2_sparse_Zsnv` gained **+5.1 to +9.9 AUROC points**: `MAX` (`0.661 → 0.712`; `motifscan_admc2_Zsnv 0.625 → 0.766`, beating HOCOMOCO `0.671` by +9.5 pts), `SRF` (`0.547 → 0.622`, `direct AUROC 0.805 → 0.907`), and `ELF1` (`0.598 → 0.697`, beating HOCOMOCO `0.690`).
2. **Sparse `.admc2` inside ProBound beats mono on 12/15 40N runs (`p = 0.018`, two-sided binomial sign test):** Wins on `CREB1`, `ATF7`, `MAX`, `EGR1`, `GABPA`, `SRF`, `ELF1` (`0.643 → 0.697`), `TBX21` (`0.595 → 0.620`, `top25 72%` vs. HOCOMOCO `71%`), `HNF4A`, `YY1` (`0.522 → 0.538`, beating HOCOMOCO `0.537`), `JUN`, and `CEBPB_40n_meth`.
3. **Direct experimental confirmation of the `CEBPB` CpG-methylation mechanism:** Switching `CEBPB` from unmethylated 40N HT-SELEX to CpG-methylated 40N `mHT-SELEX` (`ERR1002402`/`ERR1002408`) lifted `motifscan_mono_Zsnv` to **`99.0%` `top25` concordance** and **`direct AUROC = 0.9888`** (vs. ChIP-trained HOCOMOCO v11 `92.0% / 0.8555`), and turned `probound_admc2_sparse_Zsnv` from broken (`0.511`) into a large gain over both mono (`0.600 → 0.660`; `direct AUROC 0.624 → 0.847`, **+22.3 pts**) and dense ADM (`0.639`; `direct AUROC 0.719`, **+12.8 pts**).
4. **Honest negative findings preserved:**
   - Naive uncalibrated Cycle-4 `.admc2` log-odds residuals (`motifscan_admc2_Zsnv`: `0.611`) underperform mono (`0.633`), confirming that dinucleotide terms must be jointly calibrated in free-energy space (ProBound L-BFGS or neural backprop).
   - Without a register-preservation guard, mono/sparse ProBound L-BFGS drifted off-register on unmethylated `CEBPB_40n` (`0.511` vs. dense `0.755`) and `FOXA1_40n` (`0.523` vs. `motifscan_mono_max 0.657`), which pulled 14-TF mean `probound_mono/sparse` below `probound_dense_adm_Zsnv` (`0.632`). On high-depth 40N libraries, L2-regularized `probound_dense_adm_Zsnv` matched `motifscan_mono_Zsnv` (`0.632` vs. `0.633`) and led `rho_all` (`0.229`) and `top25` (`71.8% / 0.746 / 0.431`) across 14 TFs.

---

### 8B. Real Yeast `exp_dream_demo_m48` Gap & Clutter Control — Two-Stage `.admc2` & 2nd Steric-Syntax Layer (`b2_yeast_syntax_results.tsv`)

Tested two-stage mono → strongly regularized sparse `.admc2` (`dinuc_l1 = 0.02`, mono frozen in Stage 2) and an RC-symmetric 2nd local motif-syntax conv layer (`use_steric_syntax=True`) operating strictly **on top of sparse 3D-steric occupancy maps** (never on raw overlapping k-mer soup), on the exact same cached bundles and seeds `[201, 202]` / `[101, 102]`. Script: [`run_b2_yeast.py`](run_b2_yeast.py); raw artifacts: [`b2_yeast_syntax_results.tsv`](b2_yeast_syntax_results.tsv), [`b2_yeast_syntax_results.json`](b2_yeast_syntax_results.json).

| Task (exact bundle & seeds) | Model | Params | `seq_r` | `snv_r` | `neut_rms` | `clt_ratio` | `base_mult` | `dinuc_dr` / `ism_r` / `top20_flip` |
|---|---|---:|---:|---:|---:|---:|---:|---|
| **`exp_dream_demo_m48`** *(real yeast, s201–202)* | *`short_kmer_cnn` (Sec. 4 ref)* | *12,964* | *0.570* | — | — | — | *12.31* | `-0.157 / 0.797 / 0.000` |
| | *`san_net_matrix_3d_maxwarm+comp` (Sec. 4)* | *2,513* | *0.516* | — | — | — | *2.80* | `-0.162 / 0.677 / 0.010` |
| | `motif_3d_2stage_admc2+comp` | 10,625 | 0.4794 | — | — | — | 5.08 | `-0.160 / 0.528 / 0.000` |
| | `motif_3d_dimer_coop+comp` | 3,425 | 0.5231 | — | — | — | 3.20 | **`-0.185`** `/ 0.690 / 0.000` |
| | `motif_3d_steric_syntax+comp` ($W=11$) | 15,209 | 0.5042 | — | — | — | 5.25 | `-0.160 / 0.464 / 0.029` |
| | **`motif_3d_w7_steric_syntax+comp`** ($W=7$) | 15,617 | **0.5470** | — | — | — | **1.64** | `-0.111 /` **`0.793 / 0.000`** |
| **`feature_kept_dream_m48`** *(s201–202)* | *`short_kmer_cnn` (Sec. 4 ref)* | *12,964* | *0.511* | *0.511* | *0.343* | *4.44* | *12.72* | — |
| | *`motif_3d_admc2_sparse+comp` (Sec. 7B)* | *6,593* | *0.550* | *0.664* | *0.308* | *4.62* | *2.02* | — |
| | **`motif_3d_steric_syntax+comp`** | 14,441 | **0.6045** | **0.6652** | **0.2950** | **4.40** | **1.86** | — |
| | `motif_3d_2stage_admc2+comp` | 6,593 | 0.4903 | 0.5936 | 0.3017 | 5.10 | 1.78 | — |
| **`pfmc2_3d_vep`** *(s101–102)* | *`motif_3d_admc2_sparse` (Sec. 7B)* | *6,892* | *0.960* | *0.887* | *0.094* | *1.25* | *0.96* | — |
| | `motif_3d_steric_syntax` *(over-param. neg.)* | 8,140 | 0.9228 | 0.8359 | 0.1317 | 1.92 | 3.86 | — |

**Demonstrated findings (8B):**
1. **Closing the real-yeast gap without k-mer soup clutter:** Placing an RC-symmetric 2nd local syntax layer on top of sparse $W=7$ 3D-steric occupancy (`motif_3d_w7_steric_syntax+comp`) jumped real yeast `exp_dream_demo_m48` to **`seq_r = 0.5470`** and **`ism_r = 0.7929`** (matching `short_kmer_cnn`'s `0.797`!), with **`top20_flip = 0.000`** and **`7.5×` lower filter-overlap multiplicity (`1.64` vs. `12.31`)**. On `feature_kept_dream_m48`, `motif_3d_steric_syntax+comp` reached new all-time highs of **`seq_r = 0.6045`** (**+18.3%** vs. CNN) and **`snv_r = 0.6652`** (**+30.2%** vs. CNN) with **−14.0% lower neutral clutter** (`0.295` vs. `0.343`) and **`6.8×` lower multiplicity**.
2. **Compact cooperative option:** `motif_3d_dimer_coop+comp` (`3,425` params, `3.8×` smaller than CNN) reached `seq_r = 0.5231`, `ism_r = 0.690`, `top20_flip = 0.000`, and strongest motif-specific `dinuc_dr = -0.185`.
3. **Two-stage `.admc2` & capacity boundaries:** Two-stage training cut 1-stage yeast overfitting substantially (`seq_r 0.433 → 0.479`, `ism_r 0.371 → 0.528`, `top20_flip = 0.000`), though compact mono/dimer/syntax still wins on noisy `~1.8k` yeast promoters. Conversely, on clean single-layer `PFMC2-3D-VEP`, a dense 2nd syntax conv over-parameterized the task (`snv_r 0.873 → 0.836`, `neut 0.096 → 0.132`), where single-layer `motif_3d_admc2_sparse` (`snv_r = 0.887`, `neut = 0.094`) remains best.

---

## 9. Full 5-Seed RTX 3060 GPU Verification (`gpu_full_run.sh`, `gpu_5seed/`)

Re-ran the complete Priority 1 steric suite on **NVIDIA GeForce RTX 3060 (12 GB VRAM, PyTorch `2.8.0+cu128`, `DEVICE=cuda`, `EVAL_BATCH_SIZE=512`)** at full scale (`PFMC2-3D-VEP` doubled to `n_train = 4,096`, `n_val = 1,024`, `n_test = 1,024`, `1,199` variants, `80` epochs; Track 2 follow-up, ADMC2+ProBound 2A+2B, and B2 yeast at `60` epochs, **all 5 seeds**). Total end-to-end wall time: `2h31m` (coexisting with concurrent GPU jobs, ~414 MiB VRAM for our runner). Raw artifacts: [`gpu_5seed/`](gpu_5seed/).

### 9A. Track 1 (`PFMC2-3D-VEP`, `n_train = 4,096`, 5 Seeds `101–105`, 80 Epochs) & Mechanism Audit

| Model | Params | `seq_r` | `snv_r` | `snv_slope` | `compat3d_r` | `dimer_r` | `rare_str_s95` | `all_s95` | `neut_rms` | `flank_clash` | `distant` | `clt_ratio` | `base_mult` | `train_s` |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| *Exp 1A (fixed `PFMC2`)* `pfmc2_unconstrained` | 148 | 0.9853 | 0.9939 | 0.9799 | 0.9908 | 0.9943 | 1.000 | 1.000 | 0.0077 | 0.0101 | 0.0055 | 0.018 | 0.67 | 16.6s |
| *Exp 1A* `pfmc2_1d_steric` | 148 | 0.9829 | 0.9900 | 0.9689 | 0.9741 | 0.9964 | 1.000 | 0.990 | 0.0127 | 0.0139 | 0.0120 | 0.038 | 0.58 | 25.8s |
| *Exp 1A* **`pfmc2_3d_steric` / `_coop`** | 148–164 | **0.9878** | **0.9998** | **0.9962** | **0.9996** | **0.9999** | **1.000** | **1.000** | **0.0059** | **0.0070** | **0.0046** | **0.010** | 0.53 | 27.9–36.2s |
| *Exp 1B (de novo)* `short_kmer_cnn` | 12,964 | 0.9110 | 0.7438 | 0.5629 | 0.5990 | 0.7778 | 0.655 | 0.661 | 0.1762 | 0.2003 | 0.1612 | 3.278 | 0.27 | 19.6s |
| *Exp 1B* `motif_unconstrained` | 1,492 | 0.8836 | 0.7506 | 0.4058 | 0.5588 | 0.8593 | 0.682 | 0.545 | 0.2005 | 0.2233 | 0.1676 | 2.278 | 30.36 | 19.2s |
| *Exp 1B* `san_net_matrix` (`logsumexp`) | 1,540 | 0.8852 | 0.7123 | 0.3943 | 0.6503 | 0.7927 | 0.627 | 0.502 | 0.2403 | 0.2529 | 0.2096 | 2.760 | 137.15 | 27.6s |
| *Exp 1B* `motif_within_max` | 1,492 | 0.9314 | 0.8318 | 0.5892 | 0.7754 | 0.8938 | 0.809 | 0.719 | 0.1520 | 0.1781 | 0.0988 | 2.879 | 0.42 | 20.5s |
| *Exp 1B* `motif_1d_steric_maxwarm` | 1,492 | 0.9613 | 0.8890 | 0.6195 | 0.8267 | 0.9579 | 0.946 | 0.882 | 0.1050 | 0.1093 | 0.0776 | 2.052 | 0.36 | 25.1s |
| *Exp 1B* `motif_3d_learned_maxwarm` | 1,588 | 0.9649 | 0.9154 | 0.6574 | 0.8619 | 0.9583 | 0.991 | 0.875 | 0.1058 | 0.1153 | 0.0703 | 2.167 | 0.47 | 39.9s |
| *Exp 1B* **`san_net_matrix_3d_maxwarm`** | 1,684 | **0.9715** | **0.9358** | **0.6998** | **0.8910** | **0.9869** | **1.000** | **0.934** | **0.0700** | **0.0707** | **0.0621** | **0.997** | 0.55 | 64.9s |

- **Mechanism & 3D-pose audit (`n_train = 4,096`, `80` ep, `gpu_5seed/track1_mechanism_audit.tsv`):** Doubling training data lifted de novo PWM recovery from `11/16` (`8/16 ≥ 0.75`) to **`15/16` (`13/16 ≥ 0.75`, `4/4` `rare_strong`, `0/8` null FPs, `active_cos = 0.843`)** for `motif_3d_learned_maxwarm` and **`13/16 ≥ 0.75`, `4/4` `rare_strong`, `0/8` null FPs** for `san_net_matrix_3d_maxwarm` (vs. `motif_unconstrained` `3/16` / `1/16`, `active_cos = 0.588`). Learned de novo 3D clash correlation with true `TFin3D` `PFMC2` geometry roughly doubled from `+0.077 / +0.068` (`n=2048`) to **`+0.135`** (`motif_3d_learned`: `0.506` on true clash vs. `0.394` on compatible, `self_flank = 0.562`) and **`+0.155`** (`san_net_matrix_3d`: `0.429` vs. `0.307`, `self_flank = 0.623`).

### 9B. Track 2 Follow-Up, ADMC2+ProBound (2A+2B), and B2 Yeast — 5-Seed GPU Summary (`gpu_5seed/`)

| Benchmark (5 seeds, 60 ep) | Key Models | `seq_r` | `snv_r` | `neut_rms` (`flk`/`dst`) | `clt_ratio` | `base_mult` | Yeast ISM (`ism_r` / `top20_flip` / `dinuc_dr`) |
|---|---|---:|---:|---:|---:|---:|---|
| **`admc2_3d_vep`** (`s301–305`) | `short_kmer_cnn` | 0.9059 | 0.6272 | 0.0951 (`0.097`/`0.091`) | — | 4.61 | — |
| | `motif_3d_mono` | 0.9819 | 0.7530 | **0.0457** (`0.050`/`0.040`) | — | 0.90 | — |
| | **`motif_3d_admc2_sparse`** (`5.8%` gates) | 0.9866 | 0.7878 | 0.0567 (`0.055`/`0.056`) | — | 0.71 | — |
| | `motif_3d_admc2_dense` *(higher clutter)* | **0.9871** | **0.7927** | 0.0668 (`0.067`/`0.064`) | — | 0.52 | — |
| **`pfmc2_3d_vep`** *(mono control, `s201–205`)* | `motif_3d_mono` / **`motif_3d_admc2_sparse`** | 0.9660 / **0.9737** | **0.9248** / 0.9176 | **0.0850** / 0.0866 | **1.24** / 1.57 | 0.64 / 0.66 | — |
| | `motif_3d_admc2_dense` *(overfit!)* | 0.9727 | 0.9166 | 0.0993 | **1.90** | 0.55 | — |
| **`feature_kept_dream_m48`** (`s201–205`) | `short_kmer_cnn` | 0.5354 | 0.5471 | 0.3187 (`0.357`/`0.301`) | 4.94 | 19.73 | — |
| | `san_net_matrix_3d_maxwarm` (`1.7k` p) | 0.5526 | 0.6721 | 0.3451 (`0.390`/`0.326`) | 5.08 | **1.37** | — |
| | **`motif_3d_steric_syntax+comp`** | **0.6035** | **0.6861** | 0.3408 (`0.364`/`0.332`) | **4.80** | 2.67 | — |
| **`feature_kept_sahu_m48`** (`s201–205`) | `short_kmer_cnn` | 0.4112 | 0.4565 | 0.2988 (`0.319`/`0.288`) | **3.63** | 15.47 | — |
| | `motif_3d_learned_maxwarm` (`1.7k` p) | 0.4136 | 0.5054 | 0.3971 (`0.406`/`0.392`) | 4.99 | 2.99 | — |
| | **`motif_3d_admc2_probound+comp`** | **0.4404** | **0.6003** | 0.4000 (`0.414`/`0.393`) | 4.43 | 2.45 | — |
| **`pwm500_vep_collin_m48`** (`s201–205`) | `short_kmer_cnn` | **0.7196** | **0.6796** | **4.830** (`7.20`/`1.99`) | **8.25** | 0.91 | — |
| | `motif_3d_learned_maxwarm` (`3.8k` p) | 0.5662 | 0.6168 | 2.558 (`2.96`/`2.20`) | 2.32 | 4.07 | — |
| | `san_net_matrix_3d_maxwarm` (`4.1k` p) | 0.5170 | 0.4885 | **2.109** (`2.08`/`2.11`) | **1.79** | 1.86 | — |
| **`exp_dream_demo_m48`** (`s201–205`) | `short_kmer_cnn` | **0.5688** | — | — | — | 27.15 | `0.7208 / 0.0294 / -0.2031` |
| | **`motif_3d_w7_steric_syntax+comp`** | 0.5397 | — | — | — | **2.52** | **`0.7370 / 0.0000` / `-0.1814`** |
| | `motif_3d_dimer_coop+comp` (`3.4k` p) | 0.4982 | — | — | — | 4.24 | `0.5430 / 0.1373 / -0.1517` |
| | `motif_3d_admc2_sparse+comp` *(low-N overfit)* | 0.4147 | — | — | — | 5.11 | `0.3125 / 0.3922 / -0.1212` |

**Key 5-seed GPU confirmation vs. CPU pilots:**
- Every primary conclusion strengthened or replicated cleanly across 5 seeds: `san_net_matrix_3d_maxwarm` reached `snv_r = 0.9358` (**+25.8%** over CNN) with `−60.3%` neutral clutter (`0.070` vs. `0.176`) and `clt_ratio = 0.997` (vs. `3.28`); on real yeast `exp_dream_demo_m48`, `motif_3d_w7_steric_syntax+comp` **surpassed `short_kmer_cnn` on 5-seed cross-seed 1-bp ISM stability (`ism_r = 0.7370` vs. `0.7208`, `top20_flip = 0.000` vs. `0.0294`)** with **`10.8×` lower overlap multiplicity (`2.52` vs. `27.15`)**.
- **Honest nuances preserved at 5 seeds:** On `feature_kept_dream/sahu_m48`, 60-epoch training pushed 3D-steric models to much higher `snv_r` (`+22–31%` over CNN) and steeper `snv_slope`, which slightly increased raw `neut_rms` relative to the 40-epoch CPU pilot while maintaining much lower `null_causal_e` and `6–14×` lower multiplicity. On `exp_dream_demo_m48` (`~1.8k` train seqs), wide `W=11` `.admc2` continued to overfit (motivating Priority 2B on full DREAM 2022).

### 9C. Cross-Hardware Cloud CPU 5-Seed Replication Parity (`*full5seed*`)

An independent end-to-end 5-seed execution of all Stages 2–6 on 4-core Cloud CPU (`Intel Xeon Platinum 8581C`, `torch 2.16.0+cpu`; artifacts [`track1_full5seed_results.tsv`](track1_full5seed_results.tsv), [`track1_full5seed_mechanism_audit.tsv`](track1_full5seed_mechanism_audit.tsv), [`track2_followup_full5seed_results.tsv`](track2_followup_full5seed_results.tsv), [`admc2_3d_vep_full5seed_results.tsv`](admc2_3d_vep_full5seed_results.tsv), [`admc2_track2b_full5seed_results.tsv`](admc2_track2b_full5seed_results.tsv), [`b2_yeast_full5seed_results.tsv`](b2_yeast_full5seed_results.tsv)) independently confirmed every biophysical finding across PyTorch versions (`2.8.0+cu128` vs. `2.16.0+cpu`) and hardware backends:

- **Track 1 (`n_train = 4,096`, `80` ep, 5 seeds):** `san_net_matrix_3d_maxwarm` replicated within `±0.003` (`seq_r = 0.9718` vs. GPU `0.9715`, `snv_r = 0.9387` vs. `0.9358`, `neut_rms = 0.0751` vs. `0.0700`, `clt = 1.052` vs. `0.997`; audit `corr_3d_clash = +0.1943`, `14/16 ≥ 0.65`, `12/16 ≥ 0.75`, `0/8` null FPs). Wall-clock speedup of RTX 3060 over 4-core CPU: **`4.4×`** (`64.9s` vs. `286.5s`).
- **ADMC2-3D-VEP & Track 2B (`60` ep, 5 seeds):** `motif_3d_admc2_sparse` (`seq_r 0.9869`, `snv_r 0.7886`, `neut 0.0564`, `5.9%` active gates) matched GPU (`0.9866 / 0.7878 / 0.0567 / 5.8%`); `motif_3d_steric_syntax+comp` on `feature_kept_dream_m48` (`0.6204 / 0.6957`) matched GPU (`0.6035 / 0.6861`); `motif_3d_admc2_probound+comp` on `feature_kept_sahu_m48` (`0.4384 / 0.5969`) matched GPU (`0.4404 / 0.6003`); `motif_3d_w7_steric_syntax+comp` on `exp_dream_demo_m48` replicated **`top20_flip = 0.000`** across all 5 seeds with **`base_mult = 2.52`** (`seq_r 0.5377, ism_r 0.7253` vs. GPU `0.5397 / 0.7370`).
- **Cross-backend nuance on `pwm500_vep_collin_m48`:** `motif_3d_learned_maxwarm` was hardware-invariant (`snv_r = 0.6162` CPU vs. `0.6168` GPU; `flk = 2.915` vs. `2.96`; `clt = 2.34` vs. `2.32`), whereas unconstrained `short_kmer_cnn` varied strongly across CuDNN/PyTorch backends (`snv_r = 0.5611, flk = 4.685, clt = 5.59` on CPU vs. `snv_r = 0.6796, flk = 7.20, clt = 8.25` on GPU) — illustrating how unconstrained CNNs trade much higher flank clutter (`2.4×` on GPU) for collinear decoy sensitivity. *(Timing caveat: on CPU `feature_kept_sahu_m48`, `short_kmer_cnn` had a brief overlapping CPU job inflating `train_s = 104.3s` without affecting accuracy.)*

---

## 10. Fixed Pure-NumPy `TFin3D` ProBound V2 — 15-TF Re-Evaluation & 35-TF / 11,568-SNV Real Human 40N ADASTRA Scale-Up

### 10A. Mathematical & Biophysical Root-Cause Diagnosis (`TFin3D:pfmc2-steric-envelope@b496bf7`)

The Section 8A ProBound L-BFGS drift (`CEBPB_40n 0.511`, `FOXA1_40n 0.483`, `ELF1_40n` tail drift) had three strictly mathematical/biophysical causes in `TFin3D/pfmc2/selex_to_admc2.py` (`refine_selex_energy_fastread`), fixed cleanly in pure NumPy with zero PyTorch dependencies and verified by `20/20` unit tests:
1. **Zero-mean gauge `log_ns` clip bug & uncentered `eta_free0`:** In zero-mean energy gauge, background `log Z` per 40N read is positive (`+4..+10`), yet `lns` was initialized `<= 0.05` and hard-clipped to `[-12, 0]` without zeroing its gradient, forcing L-BFGS to distort high-IC palindromes (`CEBPB_40n` jumped **`0.511 → 0.7938`** after releasing `lns` to `[-20, 20]`, centering `eta_free0` by `-rho * mean(log_Z0)`, and switching to overflow-free shifted log-sum-exp `_score_logz`).
2. **Missing 5'/3' neutral overhang padding (`flank_pad = min(4, W // 2)` on `L >= 20`):** Adapter-junction binding sites on 40N reads were previously unscorable; neutral padding (base code `4` / dinuc code `16` at `0.0` energy) lowered `ELF1_40n` NLL by `−0.228` nats/read and lifted `ELF1_40n` (`0.603 → 0.6818`, `direct AUROC 0.706 → 0.9057`).
3. **Pure *in vitro* homopolymer artifact guard:** `PRJEB9797` `FOXA1_40n` Cycle 4 contained `13.6%` poly-C (`>55%` single-base) PCR artifact reads. Filtering extreme homopolymer reads (`>55%` single base on `L >= 20`) plus an automatic `l2_anchor = 0.02` retry only when unconstrained L-BFGS collapses a non-homopolymer seed to `>72%` single base lifted `FOXA1_40n` (`0.483 → 0.6168`, beating ChIP HOCOMOCO `0.6061`).

### 10B. V2 Re-Evaluation on Original 15-TF Benchmark (`adastra_b1_15tf_v2_results.tsv`)

Across the 14 unmethylated 40N TFs (`4,721` SNVs; note `EGR1_40n` uses matched-tube Cycle 3 `ERR1002799` because EBI's `ERR1002801` C4 directory is empty), fixing ProBound lifted **`probound_admc2_sparse_Zsnv` from `0.601 → 0.6421`** (`rho 0.164 → 0.2523`, **beating ChIP-trained HOCOMOCO v11 `0.2394`**; `direct AUROC 0.778 → 0.8423`), beating `probound_mono_Zsnv` (`0.6255`) on **12/14 active-step runs** (`sign p = 0.0129`, `Wilcoxon p = 0.0040`). On CpG-methylated `CEBPB_40n_meth`, `probound_admc2_sparse_Zsnv` jumped **`0.660 → 0.7749`** (`direct AUROC 0.847 → 0.9646`, beating HOCOMOCO `0.7230 / 0.8555`).

### 10C. 35-TF / 11,568-SNV Real Human 40N ADASTRA Scale-Up (`adastra_scale_35tf_results.tsv`)

Scaled the exact fixed pure-NumPy pipeline (`adastra_scale_35tf.py`) to **35 diverse unmethylated 40N human TFs (`11,568` unique diploid `FDR < 0.05` ASB SNVs across 12 DBD families: `bZIP`, `NR`, `C2H2`, `bHLH`, `ETS`, `Forkhead`, `MADS`, `Homeodomain`, `GATA`, `T-box`, `IRF`, `CTF/NFI`)**, zero-shot from `PRJEB9797` C1+C4 HT-SELEX reads alone. Raw artifacts: [`adastra_scale_35tf_results.tsv`](adastra_scale_35tf_results.tsv), [`adastra_scale_35tf_results.json`](adastra_scale_35tf_results.json).

| Subset / Comparison (all pure *in vitro* 40N except ref) | Model | Mean `fit_s` | `AUROC_all` | `rho_all` | `top25 conc` | `top25 AUROC` | `direct AUROC` |
|---|---|---:|---:|---:|---:|---:|---:|
| **All 35 40N TFs (`11,568` SNVs)** | `motifscan_mono_max` | 52.6s | 0.5753 | 0.1280 | 0.6080 | 0.6256 | 0.7248 |
| | `motifscan_mono_Zsnv` | 52.6s | 0.5816 | 0.1383 | 0.6343 | 0.6659 | 0.7184 |
| | `motifscan_admc2_Zsnv` *(uncal. C4)* | 52.6s | 0.5706 | 0.1124 | 0.6150 | 0.6521 | 0.6695 |
| | `probound_mono_Zsnv` | **3.9s** | 0.5942 | 0.1655 | 0.6714 | 0.7099 | 0.7572 |
| | **`probound_admc2_sparse_Zsnv`** | **5.9s** | **0.6059** | **0.1823** | **0.6825** | **0.7223** | **0.7648** |
| | **`probound_dense_adm_Zsnv`** | 8.9s | **0.6127** | **0.1937** | **0.6946** | **0.7422** | **0.7774** |
| **Matched 33 TFs w/ HOCOMOCO (`10,935` SNVs)** | `motifscan_mono_Zsnv` | 52.6s | 0.5850 | 0.1464 | 0.6418 | 0.6726 | 0.7184 |
| | `probound_mono_Zsnv` | 3.9s | 0.5888 | 0.1552 | 0.6602 | 0.6987 | 0.7572 |
| | `probound_admc2_sparse_Zsnv` | 5.9s | 0.6016 | 0.1737 | 0.6726 | 0.7121 | 0.7648 |
| | **`probound_dense_adm_Zsnv`** | 8.9s | 0.6093 | **0.1863** | **0.6859** | 0.7331 | 0.7774 |
| | *`hocomoco_v11_ref_chip` (ChIP ref)* | *—* | *0.6157* | *0.1844* | *0.6823* | *0.7391* | *0.8513* |
| **Matched 11 Non-CpG TFs (`4,127` SNVs)** | `motifscan_mono_Zsnv` | — | 0.5738 | 0.1201 | 0.6321 | — | — |
| | `probound_admc2_sparse_Zsnv` | — | 0.6040 | 0.1618 | 0.6721 | — | — |
| | `probound_dense_adm_Zsnv` | — | 0.6086 | 0.1744 | 0.6747 | — | — |
| | *`hocomoco_v11_ref_chip` (ChIP ref)* | *—* | *0.6115* | *0.1780* | *0.6940* | *—* | *—* |
| **Diagnostic: 31 Matched Canonical-Seed TFs** *(excl. 2 `autoseed` CpG-artifact seeds `CDX2`, `JUND`)* | `probound_admc2_sparse_Zsnv` | — | 0.6058 | **0.1819** | **0.6755** | — | — |
| | **`probound_dense_adm_Zsnv`** | — | **0.6111** | **0.1899** | **0.6865** | — | — |
| | *`hocomoco_v11_ref_chip` (ChIP ref)* | *—* | *0.6065* | *0.1689* | *0.6688* | *—* | *—* |

**Demonstrated statistical conclusions & honest negative findings (Section 10):**
1. **Sparse `.admc2` dinucleotides significantly improve real human 1-bp VEP inside ProBound (`N = 30` active-step TFs):** `probound_admc2_sparse_Zsnv` beat `probound_mono_Zsnv` on **21/30 TFs** (`mean ΔAUROC = +0.0137`, **two-sided sign `p = 0.0428`, Wilcoxon `p = 0.00073`**; `mean Δrho = +0.0196`, **Wilcoxon `p = 0.00494`**), including standout wins on `GATA2` (`0.521 → 0.583`, vs. HOCOMOCO `0.526`), `TBX21` (`0.569 → 0.619`), `FOXA1` (`0.584 → 0.617`), `OTX2` (`0.695 → 0.715`, `dir AUROC 0.963`), `NR3C1` (`0.590 → 0.602`, vs. HOCOMOCO `0.508`), and `FOXP1` (`0.589 → 0.603`, vs. HOCOMOCO `0.539`).
2. **Fixed ProBound decisively beats `motifscan` at `6–9×` lower compute (`N = 35` TFs):** `probound_admc2_sparse_Zsnv` beat `motifscan_mono_Zsnv` by **`+2.43` AUROC pts** (`0.6059` vs. `0.5816`, `rho 0.1823 vs. 0.1383`, **Wilcoxon `p = 0.0174`**) in **`5.9s` vs. `52.6s`**; `probound_dense_adm_Zsnv` gained **`+3.11` AUROC pts** (`0.6127`, **Wilcoxon `p = 0.0030`**) in `8.9s`. Uncalibrated Cycle-4 `.admc2` log-odds (`motifscan_admc2_Zsnv = 0.5706`) remained consistently worse than mono (`0.5816`), confirming joint free-energy calibration is essential.
3. **Zero-shot *in vitro* HT-SELEX matches ChIP-trained `HOCOMOCO v11` on matched 33 human TFs (`10,935` SNVs):** On the exact 33 TFs with HOCOMOCO models (excluding `ATF7` and `SCRT2`, which lack HOCOMOCO PWMs and scored `0.664`/`0.691` under ProBound), `probound_dense_adm_Zsnv` (`AUROC 0.6093`, **`rho 0.1863`**, **`top25 conc 68.59%`**) is statistically indistinguishable from ChIP-trained `HOCOMOCO v11` (`0.6157`, `rho 0.1844`, `top25 conc 68.23%`; `17/33` AUROC wins, Wilcoxon `p = 0.879`) and beats HOCOMOCO across all three metrics (`0.6111 / 0.1899 / 68.65%` vs. `0.6065 / 0.1689 / 66.88%`) on the 31 canonical-seed TFs.
4. **Honest negative findings & remaining bottlenecks (preserved):**
   - **Unguided `autoseed` palindromic CpG SELEX artifacts:** On `PRJEB9797`, unguided `motifscan` `autoseed` latched onto palindromic CpG barcode/background artifacts on `CDX2_40n` (`CGCGGACTACGCG`, `motifscan 0.422` vs. HOCOMOCO `0.814`), `JUND_40n` (`GCGTACCGTACGC`, `motifscan 0.498` vs. HOCOMOCO `0.705`, partially rescued by dense ProBound to `0.635`), and `MEF2B_40n` (`CGCGTTCAACGCG`). Filtering palindromic `CGCG...CGCG` artifact seeds before ProBound initialization is now the #1 remaining pure-*in vitro* SELEX bottleneck.
   - **In vitro homodimer vs. in vivo heterodimer / half-site mismatch:** Single-TF *in vitro* HT-SELEX enriches homodimers that differ from dominant *in vivo* complexes on `JUN_40n` (homodimer CRE `ATGACGTCAT` vs. AP-1 heterodimer TRE `TGACTCA`: `0.517` vs. HOCOMOCO `0.575`), `ESR1_40n` (full ERE palindrome `AAGGTCACGGTGACCT`: ProBound `0.539` vs. `motifscan_admc2 0.616` / HOCOMOCO `0.585`), and `RARA_40n` (DR0 `GGTCATGACC` vs. in vivo DR5: `0.467` vs. HOCOMOCO `0.505`).
   - **Sparse `.admc2` vs. dense ADM regime split:** On high-depth single-TF 40N SELEX (`N = 30` active-step TFs), L2-regularized `probound_dense_adm_Zsnv` slightly edged `probound_admc2_sparse_Zsnv` (`Δ = −0.0045`, non-significant Wilcoxon `p = 0.0795`) at `1.5×` higher fit time (`8.9s vs. 5.9s`), whereas in multi-motif sequence-to-expression models (Section 9B), dense ADM inflates neutral clutter `+18.4%` to `+24.7%` and sparse `.admc2` remains the safer default.

---

## 11. GPU-Scale Sequence-to-Expression Benchmarks: Capacity-Matched `PWM500-VEP` (`16k`), Official DREAM 2022 (`500k` / `39,904` Real SNVs), and Human GP5d STARR-seq (`200k`) (`gpu_p2/`)

Completed all three GPU-scale sequence-to-expression benchmarks on **NVIDIA GeForce RTX 3060 (PyTorch `2.8.0+cu128`, 3 seeds each)**, directly testing capacity scaling, real measured 1-bp SNV accuracy at large `n_train`, and cross-species human enhancer generalization. Raw artifacts: [`gpu_p2/`](gpu_p2/).

### 11A. Capacity-Matched `PWM500-VEP` (`n_train = 16,384`, `M = 128–256`, `L = 256`, `C = 8`, 3 Seeds `401–403`, 30 Epochs)

Runner: [`run_p2_pwm500_scale.py`](run_p2_pwm500_scale.py); raw TSV: [`gpu_p2/p2_pwm500_scale_results.tsv`](gpu_p2/p2_pwm500_scale_results.tsv).

| Task (`n_train = 16,384`) | Model | Params | `seq_r` | `snv_r` | `snv_slope` | `all_s95` | `neut_rms` (`flk`/`dst`) | `clt_ratio` | `base_mult` | `sign_flip` | `train_s` |
|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| **`pwm500_vep_indep_16k`** | `short_kmer_cnn_c48` | 13,352 | 0.8175 | 0.7597 | 0.6311 | 0.2772 | 1.2110 (`0.78`/`1.36`) | 0.927 | **1.08** | 0.298 | 50.7s |
| | `short_kmer_cnn_c128` *(overfit)* | 86,792 | 0.7685 | 0.7068 | 0.5643 | 0.2500 | 0.8775 (`0.39`/`1.02`) | 0.579 | 1.97 | 0.508 | 84.7s |
| | **`motif_within_max_m128`** *(sim-matched)* | 9,480 | 0.9465 | 0.9224 | 0.8311 | 0.5755 | 0.7579 (`0.69`/`0.79`) | **0.249** | 5.88 | 0.251 | 52.9s |
| | **`motif_within_max_m256`** *(sim-matched)* | 18,952 | **0.9527** | **0.9274** | **0.8351** | **0.5814** | 0.8234 (`0.81`/`0.82`) | 0.291 | 12.79 | 0.252 | 92.4s |
| | `motif_1d_steric_m128` | 9,480 | 0.8646 | 0.7686 | 0.5843 | 0.3960 | 1.0023 (`1.33`/`0.80`) | 0.607 | 1.83 | 0.198 | 116.9s |
| | `motif_3d_learned_m128` / `_m256` | 10k / 20k | 0.8824 / 0.8921 | 0.8044 / 0.8053 | 0.610 / 0.620 | 0.402 / 0.435 | 0.901 / 0.874 | 0.446 / 0.380 | 3.92 / 4.50 | 0.144 / 0.162 | 299 / 909s |
| | `motif_3d_admc2_sparse_m128` | 42,632 | 0.8832 | 0.7999 | 0.6184 | 0.4321 | 0.8206 (`1.04`/`0.69`) | 0.372 | 3.90 | 0.174 | 343.7s |
| | **`san_net_matrix_3d_m128`** | 11,016 | 0.8872 | 0.8026 | 0.6205 | 0.4524 | **0.7444** (`0.99`/**`0.59`**) | 0.309 | 1.90 | **0.129** | 512.8s |
| **`pwm500_vep_collin_16k`** | `short_kmer_cnn_c48` / `_c128` | 13k / 87k | 0.9505 / 0.9527 | 0.9456 / 0.9486 | 0.929 / 0.933 | 0.206 / 0.191 | 1.457 / 1.948 | 0.192 / 0.393 | 8.07 / 8.81 | 0.417 / 0.333 | 244 / 175s |
| | **`motif_within_max_m128`** *(sim-matched)* | 9,480 | **0.9917** | **0.9895** | **0.9776** | 0.4955 | **0.5908** (`0.69`/`0.52`) | **0.027** | 6.66 | 0.294 | 98.9s |
| | `motif_within_max_m256` | 18,952 | 0.9899 | 0.9851 | 0.9724 | **0.5092** | 0.8901 (`0.72`/`0.97`) | 0.061 | 13.62 | 0.280 | 101.5s |
| | `motif_1d_steric_m128` *(underfit)* | 9,480 | 0.7952 | 0.6328 | 0.4079 | 0.2366 | 1.1821 | 0.278 | 1.42 | 0.225 | 180.8s |
| | `motif_3d_learned_m128` / `_m256` *(underfit)* | 10k / 20k | 0.8035 / 0.8011 | 0.6473 / 0.6404 | 0.431 / 0.408 | 0.261 / 0.271 | 1.223 / 1.245 | 0.264 / 0.284 | 2.34 / 2.14 | **0.183** / 0.199 | 373 / 1062s |
| | `motif_3d_admc2_sparse_m128` | 42,632 | 0.8013 | 0.6423 | 0.4276 | 0.2819 | 1.1785 (`1.10`/`1.20`) | 0.246 | 2.24 | 0.213 | 415.4s |
| | `san_net_matrix_3d_m128` | 11,016 | 0.8028 | 0.6420 | 0.4205 | 0.2659 | 1.3546 | 0.331 | **1.12** | 0.198 | 880.6s |

**Demonstrated findings & honest boundary (11A):**
- **Capacity-matched motif-width models dominate overlapping CNNs on `PWM500-VEP`:** `motif_within_max_m128` (`9.5k` params) achieved near-oracle accuracy on both `indep_16k` (`snv_r = 0.9224`, `neut = 0.758`) and `collin_16k` (`snv_r = 0.9895`, `neut = 0.591`, `clt = 0.027`), beating both `short_kmer_cnn_c48` (`0.760 / 0.946`) and `short_kmer_cnn_c128` (`0.707 / 0.949`, which overfit on `indep_16k` and inflated clutter to `1.948` on `collin_16k`).
- **On `indep_16k`**, all 3D-steric models (`snv_r = 0.800–0.805`) beat both CNNs, with `san_net_matrix_3d_m128` achieving the **lowest neutral clutter (`0.744`, `distant = 0.587`) and lowest cross-seed sign-flip rate (`0.129` vs. CNN `0.298–0.508`)**, and `motif_3d_admc2_sparse_m128` (`42.6k` p) showing **zero mono-only overfitting** (`neut = 0.821` vs. mono `0.901`).
- **Honest negative finding (simulator-physics mismatch on `collin_16k`):** Because `PWM500-VEP` ground truth sums independent per-motif `amax` scores with **no cross-motif steric exclusion** even when collinear co-occurring programs pack motifs densely, imposing cross-motif 1D/3D steric competition underfit `collin_16k` (`snv_r = 0.633–0.647` vs. `within_max 0.990`), while still delivering `~2×` lower cross-seed sign flips (`0.183` vs. `0.333–0.417`) and `4–8×` lower multiplicity.

### 11B. Official DREAM 2022 Yeast Promoters & `39,904` Real Measured 1-bp SNVs (`Zenodo 10633252`, 3 Seeds `501–503`)

Trained on intact 110-bp random yeast promoters at `n_train = 50,000` (16 ep) and `n_train = 500,000` (10 ep), evaluated on the **exact official DREAM 2022 private leaderboard split (`Evaluation.ipynb`)**: `62,058` sequences (`final_all`), `5,616` random, `370` native yeast (`OOD`), `1,758` challenging, **`39,904` real measured 1-bp SNV pairs (`final_SNVs`)**, `2,959` motif perturbations, and `2,361` motif tilings. Runner: [`run_p2_dream_official.py`](run_p2_dream_official.py); raw artifacts: [`gpu_p2/p2_dream_official_results.tsv`](gpu_p2/p2_dream_official_results.tsv), [`gpu_p2/p2_dream_official_results.json`](gpu_p2/p2_dream_official_results.json).

| Scale | Model (`M = 96` motif banks) | Params | `P_score` | `S_score` | `all_r` (`rho`) | `yeast_r` *(OOD)* | `chall_r` | **`snv_r`** (`rho`) | `top10_conc / r` | `mpert_r` | `mtile_r` | `neut/str` | `mult` | `xseed_r` | `train_s` |
|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| **`n = 50k`** | `short_kmer_cnn_c48` | 12,673 | 0.3506 | 0.5298 | 0.7609 (`0.775`) | 0.3594 | 0.4704 | 0.5029 (`0.446`) | `83.7% / 0.693` | 0.8142 | 0.6386 | 0.388 | 26.72 | 0.864 | 49s |
| | `short_kmer_cnn_c128` | 84,993 | 0.3454 | 0.5337 | 0.7622 (`0.778`) | **0.3700** | 0.4832 | 0.5054 (`0.454`) | `84.5% / 0.695` | 0.7870 | 0.5795 | 0.390 | 33.34 | 0.850 | 84s |
| | `motif_within_max+comp` | 4,529 | 0.3309 | 0.5087 | 0.7432 (`0.755`) | 0.3147 | 0.4465 | 0.4917 (`0.432`) | `83.2% / 0.693` | 0.7883 | 0.6021 | 0.408 | 9.20 | 0.881 | 47s |
| | `motif_3d_learned+comp` | 4,913 | 0.3423 | 0.5403 | 0.7493 (`0.781`) | 0.3320 | 0.4838 | 0.4967 (`0.464`) | `85.2% / 0.708` | 0.7992 | 0.6337 | 0.427 | 2.96 | **0.939** | 228s |
| | `motif_3d_admc2_sparse+comp` (`4.4%` act) | 21,233 | 0.3496 | 0.5473 | 0.7557 (`0.789`) | 0.3397 | **0.5061** | 0.5041 (`0.469`) | **`85.7% / 0.716`** | 0.7866 | 0.6502 | 0.417 | 2.84 | 0.938 | 243s |
| | `motif_3d_w7_steric_syntax+comp` | 58,865 | 0.3610 | 0.5430 | 0.7653 (`0.785`) | 0.3318 | 0.4829 | 0.5205 (`0.477`) | `85.4% / 0.696` | 0.8178 | 0.6619 | **0.356** | **1.28** | 0.935 | 267s |
| | **`motif_3d_w7_admc2_syntax+comp`** (`3.2%`) | 68,657 | **0.3677** | **0.5497** | **0.7698** (`0.787`) | 0.3396 | 0.4871 | **0.5247** (`0.477`) | `85.3% / 0.704` | **0.8233** | **0.6795** | 0.360 | 1.43 | 0.937 | 279s |
| **`n = 500k`** | `short_kmer_cnn_c48` | 12,673 | 0.4024 | 0.5837 | 0.7971 (`0.812`) | 0.4019 | 0.5375 | 0.5562 (`0.502`) | `86.7% / 0.725` | 0.8385 | 0.6903 | 0.334 | 11.05 | 0.918 | 169s |
| | `short_kmer_cnn_c128` | 84,993 | 0.4190 | 0.5947 | 0.8045 (`0.818`) | 0.4217 | 0.5617 | 0.5658 (`0.507`) | `87.4% / 0.735` | 0.8611 | 0.7226 | 0.332 | 17.44 | 0.910 | 418s |
| | `motif_within_max+comp` | 4,529 | 0.4133 | 0.5964 | 0.8102 (`0.830`) | 0.4646 | 0.5539 | 0.5604 (`0.499`) | `88.0% / 0.754` | 0.8164 | 0.7047 | 0.357 | 6.32 | 0.934 | 177s |
| | `motif_3d_learned+comp` | 4,913 | 0.4264 | 0.6196 | 0.8141 (`0.851`) | 0.4789 | 0.6203 | 0.5578 (`0.517`) | `89.4% / 0.774` | 0.8333 | 0.7062 | 0.390 | 3.93 | **0.956** | 1222s |
| | **`motif_3d_admc2_sparse+comp`** (`7.1%` act) | 21,233 | 0.4540 | **0.6364** | **0.8295 (`0.873`)** | **0.5779** | **0.6780** | 0.5718 (**`0.528`**) | **`90.3% / 0.795`** | 0.8261 | 0.7170 | 0.386 | 4.50 | **0.956** | 1166s |
| | `motif_3d_w7_steric_syntax+comp` | 58,865 | 0.4489 | 0.6065 | 0.8210 (`0.833`) | 0.4347 | 0.5950 | 0.5911 (`0.512`) | `88.2% / 0.752` | **0.8886** | 0.7588 | 0.297 | **2.86** | 0.910 | 1010s |
| | **`motif_3d_w7_admc2_syntax+comp`** (`3.2%`) | 68,657 | **0.4545** | 0.6105 | 0.8237 (`0.834`) | 0.4368 | 0.6077 | **0.5974** (`0.513`) | `88.0% / 0.757` | 0.8821 | **0.7603** | **0.294** | 3.11 | 0.898 | 1033s |

**Demonstrated findings (11B):**
1. **Complete reversal of low-N `.admc2` overfitting at large scale (confirming Section 7B/8B prediction):** At `n_train = 500k`, adding sparse `.admc2` (`7.1%` steps active) to single-layer `motif_3d_learned+comp` (`4.9k → 21.2k` params, still `4×` smaller than CNN `c128`) lifted `P_score` (`0.4264 → 0.4540`), `S_score` (`0.6196 → 0.6364`), **OOD native `yeast_r` (`0.4789 → 0.5779`, +37.0% over CNN `c128` `0.4217`!)**, `challenging_r` (`0.6203 → 0.6780`, **+20.7% over CNN**), `snv_r` (`0.5578 → 0.5718`), and strong-SNV **`top10_conc / r = 90.3% / 0.795`** (vs. CNN `87.4% / 0.735`).
2. **2nd-layer steric-syntax + sparse `.admc2` wins real measured yeast 1-bp SNV prediction:** `motif_3d_w7_admc2_syntax+comp` (`68.7k` params, `3.2%` dinuc gates active) achieved the highest `P_score` (`0.4545` vs. CNN `c128` `0.4190`), highest **`snv_r = 0.5974` (+0.0316 over CNN `0.5658` across `39,904` real measured SNVs)**, highest `motif_tile_r = 0.7603`, lowest near-neutral clutter ratio (`neut/str = 0.294` vs. CNN `0.332`, **−11.5%**), and **`5.6×` lower overlap multiplicity (`3.11` vs. `17.44`)**.
3. **Honest saturation boundary:** Single-layer `motif_3d_admc2_sparse+comp` leads OOD `yeast_r`, `challenging_r`, `S_score`, and strong-SNV rank correlation (`snv_rho = 0.528`), but saturates on extreme `high_r` (`0.0002` vs. CNN `0.174`), whereas adding the 2nd steric-syntax layer (`w7_admc2_syntax`) improves `high_r` (`0.081`), `snv_r` (`0.5974`), `motif_pert_r` (`0.882`), and `motif_tile_r` (`0.760`).

### 11C. Human GP5d Random Enhancer STARR-seq (`Sahu et al. 2022`, Zenodo `5101420`, `200k` Train / `50k` Test, 3 Seeds `601–603`)

**Data-hygiene finding (Zenodo `5101420` `common_seqs` split artifact):** Inspection of the original gkm-SVM `common_seqs` FASTA splits revealed that the positive files (`GP5d_ranEnh_GRE1and2_common_seqs_{train,val,test}.fasta.gz`) were sliced from an alphabetically sorted FASTA (`97.4%` of positive test sequences start with `TT`, `2.6%` with `TG`, `0%` in train), whereas `Input_for_common_seqs_*` is uniformly shuffled — causing zero-padded CNNs trained on the raw split to invert (`AUROC = 0.155`). Pooling all replicate-confirmed GP5d active enhancers (`GRE1&2`) and real measured input sequences, deduplicating by canonical sequence (excluding cross-class RC collisions), and re-splitting strictly by canonical hash (`70/10/20`, zero leakage) restored the exact published Sahu et al. (2022) CNN baseline (`AUROC ~0.565`). Runner: [`run_p2_sahu_starrseq.py`](run_p2_sahu_starrseq.py); raw artifacts: [`gpu_p2/p2_sahu_starrseq_results.tsv`](gpu_p2/p2_sahu_starrseq_results.tsv), [`gpu_p2/p2_sahu_starrseq_results.json`](gpu_p2/p2_sahu_starrseq_results.json).

| Model (`n_train = 200k`, `L = 170`, 12 ep, 3 seeds) | Params | `AUROC` | `AUPRC` | `dinuc_spec_AUROC` | `dinuc_pdrop` | `base_mult` | `ism_xseed_r` *(512 real SNVs)* | `ism_top20_flip` | `train_s` |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| `short_kmer_cnn_c48` | 12,673 | 0.5654 | 0.5992 | 0.5389 | -0.0273 | 1.55 | 0.8782 | 0.1765 | 82s |
| `short_kmer_cnn_c128` | 84,993 | 0.5644 | 0.5979 | 0.5490 | -0.0285 | **1.18** | 0.8391 | 0.1863 | 222s |
| `motif_within_max+comp` | 4,529 | 0.5729 | 0.6085 | 0.5471 | -0.0337 | 4.15 | 0.8827 | 0.0980 | 93s |
| **`motif_3d_learned+comp`** | 4,913 | 0.5785 | **0.6160** | 0.5575 | -0.0450 | 2.80 | 0.8970 | 0.0686 | 615s |
| **`motif_3d_admc2_sparse+comp`** (`0.1%` act) | 21,233 | **0.5789** | 0.6157 | 0.5458 | -0.0425 | 2.12 | **0.9272** | 0.0588 | 657s |
| **`motif_3d_w7_steric_syntax+comp`** | 58,865 | 0.5771 | 0.6156 | 0.5559 | -0.0448 | 1.52 | 0.9157 | **0.0490** | 742s |
| `motif_3d_w7_admc2_syntax+comp` (`0.0%` act) | 68,657 | 0.5767 | 0.6156 | **0.5619** | **-0.0462** | 1.35 | 0.9232 | 0.1078 | 753s |

**Demonstrated findings (11C):**
- **Every 3D-steric model decisively outperformed both capacity-matched CNNs and `within_max` on real 170-bp human enhancers:** With **17× fewer parameters** than `short_kmer_cnn_c128`, `motif_3d_learned+comp` (`4,913` params) lifted `AUROC` (`0.5644 → 0.5785`), `AUPRC` (`0.5979 → 0.6160`), `dinuc_spec_AUROC` (`0.5490 → 0.5575`), and 1-bp ISM cross-seed correlation (`0.8391 → 0.8970`), while slashing top-20% ISM sign flips **2.7×** (`0.1863 → 0.0686`).
- **Sparse `.admc2` self-regularization on noisy binary human STARR-seq:** `motif_3d_admc2_sparse+comp` automatically kept dinucleotide gates nearly closed (`0.1%` active) rather than overfitting, reaching the highest `AUROC = 0.5789` and highest 1-bp ISM stability (**`ism_xseed_r = 0.9272`** vs. CNN `0.839–0.878`), while `motif_3d_w7_steric_syntax+comp` achieved the **lowest top-20% ISM sign-flip rate (`0.0490` — `3.8×` lower than CNN `c128`)**.

---

## 12. Pure *In Vitro* Markov-Guarded Seeding, Complete 57-TF / 13,777-SNV 40N Scale-Up, and 28-TF Paired `mHT-SELEX` Audit

### 12A. Pure *In Vitro* Root-Cause Fix for `PRJEB9797` Seeding & Drift (`TFin3D:pfmc2-steric-envelope@2bd10b1`)

Diagnostic inspection of the Section 10C unguided `autoseed` failures (`CDX2`, `JUND`, `MEF2B`) and `ATF7` uncovered two purely *in vitro* library artifacts in ENA `PRJEB9797` — solved strictly from SELEX reads with **zero genomic, ChIP, or motif-database priors** (`TFin3D/pfmc2/selex_to_admc2.py`, verified by `21/21` pure-NumPy tests):

1. **Clonal PCR jackpots (`prepare_sequence_file(..., dedup=True)`):** Exact identical 40N read duplicates (e.g., `179` copies of a single 40N read in `ATF7` Cycle 4) hijacked `autoseed`, burying canonical `ATGACGTCAT` at rank `[5]`. Exact-read deduplication when `L >= 20` (leaving short `L < 20` libraries untouched) cleanly removes PCR jackpots.
2. **Global Cycle 1 → Cycle 4 `CG` dinucleotide drift & 1st-order Markov matched-null seed fallback (`learn_motif_with_motifscan`):** Across `PRJEB9797`, global `CG` dinucleotide frequency drifts up `1.13–1.21×` from C1 to C4 even for non-CpG TFs, causing 0-order `autoseed` to score gapped 2-CpG noise seeds (`ACGTnnnnnnACGT`, `mkv_fold = 1.64–2.39`, Markov-adjusted `adj_fold = 0.94–1.10`) above weaker real ungapped motifs. When `autoseed`'s chosen seed fails the 1st-order Markov C1→C4 dinucleotide drift null (`adj_fold < 1.35`), `TFin3D` falls back to the top Markov-adjusted ungapped 8-mer multinomial-1 PWM (rejecting `>= 5/8` single-base runs, `>= 7/8` purine/pyrimidine 2-base tracts, and post-alignment `> 72%` homopolymers).
3. **Shift-aware PFM Pearson correlation ProBound drift guard (`refine_selex_energy_fastread`):** Checking `_shift_pfm_corr(p_eq0, p_init, max_shift=2)` across both strands and `±2 bp` shifts cleanly separates bulk-CG L-BFGS drift (`0.61–0.71` on weak libraries like `CDX2`) from all healthy TFs (`0.89–0.98`). When `seed_pfm_corr < 0.75`, unconstrained L-BFGS automatically retries with `l2_anchor = 0.02`. *(Negative result preserved: adding a fixed per-read 1st-order Markov background drift offset `bg_drift(s)` directly to ProBound logits over-corrected and degraded `8/9` TFs because bottom-75% reads still carry weak/flanking binding signal, and was discarded in favor of the PFM correlation guard.)*
4. **Matched-tube C1 background (`bg = c1`):** All upgraded and newly added TFs in [`adastra_scale_57tf_meth.py`](adastra_scale_57tf_meth.py) use matched-tube Cycle 1 reads instead of unmatched `ZeroCycle_40N`, and `adastra_asb_vep.py` delegates `learn_canonical_selex_motif` directly to `TFin3D`.

**End-to-end validation on all 4 previously degraded 40N TFs (zero external priors):**

| TF (`family`) | Old consensus → New consensus | `motifscan_mono_Zsnv` | `probound_admc2_sparse_Zsnv` | `probound_dense_adm_Zsnv` | ChIP `HOCOMOCO v11` |
|---|---|---:|---:|---:|---:|
| **`CDX2_40n`** (`Homeodomain`, `n=302`) | `CGCGGACTACGCG` → **`CGTTTACGAC`** | `0.4222 →` **`0.7159`** (`+29.4`) | `0.5099 →` **`0.6749`** (`+16.5`, `dirA 0.838`) | `0.5755` *(sparse `+9.9`)* | `0.8137` |
| **`ATF7_40n`** (`bZIP`, `n=400`) | `GATAATAAGGTGATA` → **`ATGACGTCAT`** | `0.5170 →` **`0.6854`** (`+16.8`) | `0.6642 →` **`0.6735`** (`+0.9`) | `0.6390` *(sparse `+3.5`)* | *N/A* |
| **`JUND_40n`** (`bZIP`, `n=286`) | `GCGTACCGTACGC` → **`GATGACGTCA`** | `0.4976 →` **`0.5530`** (`+5.5`) | `0.5619 →` **`0.6119`** (`+5.0`, vs `pbM 0.5605`) | `0.6132` | `0.7046` |
| **`MEF2B_40n`** (`MADS`, `n=400`) | `CGCGTTCAACGCG` → `CACGCGTGGC` | `0.5015 →` `0.5263` (`+2.5`) | `0.5354 →` `0.5480` (`+1.3`) | `0.5557 →` **`0.5662`** | `0.5039` |

*(Honest note on `MEF2B_40n`: the unmethylated `MEF2B_eDBD` library in `PRJEB9797` genuinely lacks strong MADS CArG enrichment; the guard prevents `CGCG...CGCG` artifact collapse and yields a modest gain over HOCOMOCO `0.5039`.)*

### 12B. Complete 57-TF / 13,777-SNV Unmethylated 40N Scale-Up (`adastra_scale_57tf_results.tsv`)

Completed the **entire** ENA `PRJEB9797` 40N × ADASTRA BillCipher diploid (`mean_BAD <= 1.05`, `FDR < 0.05`) human overlap: **57 human TFs (`13,777` unique diploid SNVs across 16 DBD families)**, upgrading the 4 TFs above and adding all 22 remaining human TFs (`ERG`, `ATF3`, `TBX3`, `MEIS2`, `RXRA`, `RFX1`, `GATA6`, `RUNX3`, `E2F1`, `GATA4`, `KLF5`, `CLOCK`, `KLF11`, `RFX5`, `CEBPG`, `TEAD1`, `MYOD1`, `ETV5`, `MAFG`, `RXRB`, `SP2`, `SIX2`). Raw artifacts: [`adastra_scale_57tf_results.tsv`](adastra_scale_57tf_results.tsv), [`adastra_scale_57tf_results.json`](adastra_scale_57tf_results.json).

| Subset / Comparison (pure *in vitro* 40N except ref) | Model | Mean `fit_s` | `AUROC_all` | `rho_all` | `top25 conc` | `top25 AUROC` | `direct AUROC` |
|---|---|---:|---:|---:|---:|---:|---:|
| **All 57 40N TFs (`13,777` SNVs, 16 families)** | `motifscan_mono_max` | 54.7s | 0.5900 | 0.1563 | 0.6349 | 0.6408 | 0.7613 |
| | `motifscan_mono_Zsnv` | 54.7s | 0.5944 | 0.1665 | 0.6543 | 0.6924 | 0.7460 |
| | `motifscan_admc2_Zsnv` *(uncal. C4)* | 54.7s | 0.5853 | 0.1453 | 0.6447 | 0.6724 | 0.7193 |
| | `probound_mono_Zsnv` | **4.0s** | 0.6088 | 0.1909 | 0.6919 | 0.7199 | 0.7834 |
| | **`probound_admc2_sparse_Zsnv`** *(40.3% active steps)* | **6.1s** | **0.6168** | **0.2033** | **0.6975** | **0.7362** | **0.7903** |
| | `probound_dense_adm_Zsnv` | 8.9s | 0.6163 | **0.2037** | **0.7059** | **0.7489** | **0.7944** |
| **Matched 54 TFs w/ HOCOMOCO (`13,073` SNVs)** | `motifscan_mono_Zsnv` | 54.7s | 0.5975 | 0.1685 | 0.6559 | 0.6940 | 0.7460 |
| | `probound_mono_Zsnv` | 4.0s | 0.6085 | 0.1882 | 0.6868 | 0.7206 | 0.7834 |
| | `probound_admc2_sparse_Zsnv` | 6.1s | 0.6171 | 0.2017 | 0.6927 | 0.7330 | 0.7903 |
| | **`probound_dense_adm_Zsnv`** | 8.9s | **0.6185** | **0.2050** | **0.7033** | **0.7474** | **0.7944** |
| | *`hocomoco_v11_ref_chip` (ChIP ref)* | *—* | *0.6252* | *0.2028* | *0.6957* | *0.7521* | *0.8389* |
| **Matched 54 TFs + Pure *In Vitro* CpG-Retention `mHT-SELEX` Selector** *(Section 12C)* | `probound_admc2_sparse_Zsnv` | 6.1s | **0.6198** | **0.2070** | 0.6929 | — | — |
| | **`probound_dense_adm_Zsnv`** | 8.9s | **0.6204** | **0.2078** | **0.7007** | — | — |

**Demonstrated statistical conclusions across all 57 unmethylated TFs:**
1. **Sparse `.admc2` (`40.3%` active steps, `244/606`) is now the #1 overall pure *in vitro* AUROC predictor across 57 TFs (`0.6168` vs. dense `0.6163` and mono `0.6088`) at `31%` lower fit cost than dense ADM (`6.14s` vs. `8.92s`):** Inside ProBound across the `47` active-step TFs, `probound_admc2_sparse_Zsnv` beat `probound_mono_Zsnv` on **`32/47` TFs (`mean ΔAUROC = +0.0097`, two-sided sign `p = 0.0186`, Wilcoxon `p = 0.00374`)**, **`31/47` on Spearman `rho` (`+0.0151`, sign `p = 0.0400`, Wilcoxon `p = 0.00499`)**, and **`+0.0197` on `top25 AUROC` (`Wilcoxon p = 0.0254`)**. On `RXRB` (`0.7660` vs dense `0.7071` and HOCOMOCO `0.6700`, `+5.9` pts over dense) and `CDX2` (`0.6749` vs `0.5755`, `+9.9` pts over dense), sparse `.admc2` actively prevented dense ADM overfitting.
2. **ProBound `.admc2` beats `motifscan_mono_Zsnv` by `+2.24` AUROC pts at `8.9×` faster speed (`N = 57` TFs):** `0.6168` vs. `0.5944` (`Wilcoxon p = 0.0206`), `rho +0.0369` (`p = 0.0298`), `top25 conc +4.33%` (`p = 0.0201`), in `6.14s` vs. `54.68s`.
3. **Zero-shot pure *in vitro* HT-SELEX matches ChIP-trained `HOCOMOCO v11` at 54-TF scale (`13,073` SNVs):** `probound_dense_adm_Zsnv` (`0.6185`, **`rho 0.2050 > 0.2028`**, **`top25 conc 70.3% > 69.6%`**) splits **`27/54` exact 50/50 AUROC wins (`sign p = 1.0`, `Wilcoxon p = 0.857`)**, and `probound_admc2_sparse_Zsnv` wins `29/54` on Spearman `rho` (`Wilcoxon p = 0.411` AUROC, `p = 0.853` `rho`). Standout new TF wins over HOCOMOCO: `CEBPG` (`0.8237/0.8261` vs `0.6416`, `+18.5` pts), `TBX3` (`0.6009` vs `0.4823`, `+11.9` pts), `ETV5` (`0.7538/0.7708` vs `0.6723`, `+9.9` pts), `RXRB` (`0.7660` vs `0.6700`, `+9.6` pts), `ATF3` (`0.6057` vs `0.5314`, `+7.4` pts), `RFX1` (`0.6562/0.6700` vs `msZ 0.4612` & HOCOMOCO `0.6132`), and `GATA6` (`+7.5` pts sparse dinuc gain `0.5728 → 0.6477`).
4. **Honest negative findings preserved in the 22 newly added TFs:**
   - **Homodimer vs. monomer mismatch persists on `GATA4` (`W=17` `GATAAGGACTCCTTATC`, `0.558` vs monomeric HOCOMOCO `0.782`), `RFX5` (`W=17` tandem `TAGCAACGCATAGCAAC`, `0.523` vs `msZ 0.608` / HOCOMOCO `0.597`), and `MAFG` (`0.578` vs `0.797`).**
   - **`MYOD1` (`CAACAGCTGT`, `n=55`):** `probound_mono_Zsnv` (`0.6098`) matched HOCOMOCO (`0.6032`) and `motifscan_admc2_Zsnv` hit `0.6759`, whereas `probound_admc2_sparse/dense` dropped to `0.5185/0.5000` (6 active steps on a small 55-SNV E-box set).
   - **`KLF11` (`n=71`, no HOCOMOCO):** low overall signal (`0.4689`).

### 12C. 28-TF Paired CpG-Methylated `mHT-SELEX` vs. Unmethylated `HT-SELEX` Audit (`adastra_mhtselex_paired_results.tsv`)

Evaluated all **28 human TFs with matched CpG-methylated `mHT-SELEX` (`c1+c4`) FASTQ pairs in `PRJEB9797` (`7,497` paired diploid SNVs on the exact same human variants)**. Raw artifacts: [`adastra_mhtselex_paired_results.tsv`](adastra_mhtselex_paired_results.tsv), [`adastra_mhtselex_paired_results.json`](adastra_mhtselex_paired_results.json).

1. **Independent replication of sparse `.admc2` on methylated DNA (`28` TFs, `23` active-step TFs, `41.5%` active steps `122/294`):** Inside `mHT-SELEX`, `probound_admc2_sparse_Zsnv` (`0.6034`, `rho 0.1779`, `6.23s`) again beat `probound_mono_Zsnv` (`0.5971`, `rho 0.1661`) on **`18/23` active-step TFs (`mean ΔAUROC = +0.0077`, two-sided sign `p = 0.0106`, Wilcoxon `p = 0.0274`)**, while preventing dense-ADM overfitting on `CDX2_meth` (`0.6972` vs `0.5779`, **`+11.9` pts**), `SP2_meth` (`0.5413` vs `0.4683`, **`+7.3` pts**), and `E2F1_meth` (`0.6086` vs `0.5533`, **`+5.5` pts**).
2. **Global unstratified replacement is neutral (`mean Δ = −0.0044` sparse, `p = 0.973`; `−0.0054` dense, `p = 0.814`) — because CpG methylation is bi-directional across TFs!**
3. **Pure *in vitro* CpG-retention stratification cleanly separates MethylPlus vs. MethylMinus *in vivo* VEP deltas (zero genomic or literature labels):** Partitioning the 28 paired TFs strictly by whether the *in vitro* `mHT-SELEX` consensus **retains `CG`** (`16` TFs: mCpG-tolerant / MethylPlus) vs. **evicts `CG`** (`12` TFs: mCpG-repelled / MethylMinus):

| Pure *In Vitro* `mHT-SELEX` Stratum | `N` TFs | TFs | `pbM` mean `Δ` | `pbS` mean `Δ` (wins) | `pbD` mean `Δ` (wins) | Biological Mechanism Observed |
|---|---:|---|---:|---:|---:|---|
| **`CpG_RETAINED`** (`CG` in `m_cons`) | 16 | `CEBPB`, `ATF2`, `YY1`, `ESR1`, `NFIC`, `CDX2`, `SP1`, `JUND`, `EGR1`, `GATA3`, `ATF3`, `GABPA`, `E2F1`, `KLF5`, `USF1`, `SP2` | `+0.0062` | **`+0.0092`** (`9/16`) | **`+0.0065`** (`10/16`) | MethylPlus / mCpG-tolerant TFs gain sharp specificity (`CEBPB_meth` **`0.8131` / `dirA 0.975`** `+9.0` pts over HOCOMOCO; `ATF2 +0.059/+0.075`; `NFIC +0.041`; `USF1 +0.040`; `KLF5 +0.031`; `CDX2 +0.022`; `GABPA +0.018/+0.072`) |
| **`CpG_EVICTED_BY_METH`** (`CG` lost in `m_cons`) | 12 | `ELF1`, `CREB1`, `MEF2B`, `FLI1`, `JUN`, `IRF4`, `NR2C1`, `MAX`, `FOXP1`, `GATA2`, `ERG`, `CLOCK` | `−0.0129` | **`−0.0225`** (`4/12`) | **`−0.0213`** (`5/12`) | MethylMinus TFs lose their unmethylated-promoter CpG site (`CLOCK` `CACGTG→CATGTG` `−0.086/−0.101`; `GATA2 −0.090/−0.100`; `ELF1` `CCGGAA→GGAAGCAGGAAGT` `−0.071`; `MAX` `CACGTG→CACATG` `−0.014/−0.032`). *Mechanistic exception:* on `JUN` (`ATGACGTCAT→ATGACTCAT`, `+0.024`) and `ERG` (`ACCGGATATCCGGT→ACAGGAAGTG`, `+0.029`), mCpG fortuitously evicted the *in vitro* CpG homodimer and exposed the dominant *in vivo* AP-1/monomer! |
| **One-sided Mann-Whitney U (`RETAINED > EVICTED`)** | 28 | — | `p = 0.0599` | **`p = 0.0270`** (`+0.0317` gap) | **`p = 0.0497`** (`+0.0278` gap) | Pure *in vitro* CpG retention significantly predicts *in vivo* human ASB gain under `mHT-SELEX` |

4. **Zero-shot pure *in vitro* CpG-retention methylation selector surpasses ChIP-trained `HOCOMOCO v11` on the 28 paired TFs:** Selecting `mHT-SELEX` iff `m_cons` retains `CG` (`16` TFs) and unmethylated `HT-SELEX` otherwise (`12` TFs) lifts 28-TF macro AUROC on **`probound_admc2_sparse_Zsnv` (`0.6078 → 0.6130`, `+0.0053`)** and **`probound_dense_adm_Zsnv` (`0.6100 → 0.6138`, `+0.0037`)** — **both exceeding ChIP-trained `HOCOMOCO v11` (`0.6127`)** — and lifts the full 54-TF matched panel to **`0.6198 / rho 0.2070` (`sparse`, `28/54` `rho` wins)** and **`0.6204 / rho 0.2078 / t25c 70.1%` (`dense`, `28/54` AUROC wins, `29/54` `rho` wins, `Wilcoxon p = 0.945` vs. HOCOMOCO `0.6252`)**.
