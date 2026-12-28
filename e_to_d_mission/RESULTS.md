# Discriminating Results: Direct Input Feature Injection `[X, E(X)]` vs. Synthetic Data Pooling ($D \cup D_E$) vs. Co-Fed Multi-Assay / Invariance vs. Empirical-Bayes $\Lambda_\phi(E)$

Executed on RTX 3060 across two real biological benchmarks with zero leakage and mandatory **permuted/shuffled-$E$ null controls** (`e-to-d-translation-mission`). Raw per-seed outputs are committed in [`results/gb1_e_to_d_results.json`](results/gb1_e_to_d_results.json) and [`results/dna_e_to_d_results.json`](results/dna_e_to_d_results.json).

---

## Executive Takeaway (Honest Update to Initial Hypothesis)

1. **Injecting $E_{\text{data}}$ directly into the input data tensor $X \mapsto [X, \phi_E(X)]$ (no alternation, real $Y$ only) won decisively on real human DNA and tied for #1 neural arm on cold GB1—with near-zero shuffled-null cost.**
   - On `HepG2 + K562` lentiMPRA + `15,341` Kircher/CAGI5 SNVs, `[X_4, E_160]` (`2a_inject_E_into_X`) swept every metric (`+0.0379` HepG2 $R^2$, `+0.0453` K562 $R^2$, **`+0.0907`** CAGI5 SNV $r$: `0.2994 → 0.3901`) and beat its column-shuffled null by `+0.040 R²` and `+0.0628` CAGI5 $r$, while the shuffled null cost almost nothing (`-0.0025` HepG2, `+0.0019` K562).
   - On cold GB1 (`2QMT.pdb`), `[X, phi_E(X)]` (`3a_inject_E_into_X_cnn`) gained `+0.0129 R²` over pure neural $D$ (`0.9035 → 0.9164`, `+0.0084` genuine 3D signal above its permuted-PDB null `0.9080`) with zero permuted-null damage.
2. **Naive synthetic data pooling ($D \cup D_E$ with calibrated synthetic $Y_E$) was weak for transferring factual $E_{\text{data}}$:**
   - On DNA, `3a_pool_DE_into_D` barely cleared its shuffled null (`CAGI5 r = 0.3237` vs `0.3167`).
   - On GB1, `4a_pool_DE_into_D_cnn` (`0.9138`) was matched/beaten by its own permuted-PDB null (`4b = 0.9157`)—proving the `+0.010 R²` lift came from smuggling **$E_{\text{law}}$** (two-state Boltzmann additivity from singles), **not** from `2QMT.pdb` 3D contacts.
   - Sequential pretraining on $D_E \to$ fine-tuning on $D$ (`4c_seq_pretrain_DE_cnn`) lost **~80%** of that gain to **catastrophic forgetting** (`0.9057` vs `0.9138` pooled), directly confirming the "medicine with the food" anti-forgetting hypothesis.
3. **Co-fed auxiliary supervision (`D_vitro` / distant-pair invariance) works cleanly when zero extra test-time channels are required, but trades stem capacity on DNA:**
   - On GB1, co-fed distant-pair zero-epistasis invariance (`5a_cofed_invariance_cnn`) was the #1 neural arm (`R² = 0.9176, r = 0.9601`, `+0.0059` above permuted null).
   - On DNA, co-fed `D_vitro` (`5a`) lifted zero-shot CAGI5 (`0.2994 → 0.3564`, `+0.0368` above shuffled null) using pure 4-ch `ACGT` at inference, but slightly reduced bulk `R²` (`-0.005`) as the 96-ch stem shared bandwidth with 160 TF targets.
4. **Exact $E_{\text{law}}$ inside the graph remains king when known:** On cold GB1, joint two-state Boltzmann (`1_pure_D_boltz: R² = 0.9292`, `6a_eb_prior_boltz: 0.9297`) beat all neural arms (`≤ 0.9176`) by `+0.012 R²`. At `N = 4,400` doubles across `1,540` pairs, two-state $E_{\text{law}}$ already saturates `93%` variance, leaving only `+0.0005` for Empirical-Bayes 3D contact shrinkage (explaining why earlier discrete between-cycle EKI rejected `2QMT.pdb`).

---

## Experiment 1 — Cold Protein G GB1 (`SPG1_STRSG_Olson_2014` + `2QMT.pdb`, 3 Seeds)

Strict mutational-order split (`N_tr = 5,288` [85% singles + 4,400 doubles], `N_va = 1,357`, `N_te = 2,400` completely unseen doubles; seeds `0, 1, 2`; [`run_gb1_e_to_d_test.py`](run_gb1_e_to_d_test.py)):

| Arm | All Unseen Doubles $R^2$ | All $r$ | 3D Contacts ($\le 8\,\text{\AA}$) $R^2$ | Distant ($> 8\,\text{\AA}$) $R^2$ | Real vs. Permuted Null ($\Delta R^2$) |
|---|---:|---:|---:|---:|---:|
| **`6a_eb_prior_boltz`** ($E_{\text{law}}$ + EB $\Lambda_\phi(E)$) | **`+0.9297 ± 0.0028`** | **`+0.9646`** | `+0.9046` | **`+0.9411`** | `+0.0001` |
| `6b_eb_prior_boltz_PERM` *(null)* | `+0.9296 ± 0.0030` | `+0.9646` | `+0.9062` | `+0.9401` | — |
| `1_pure_D_boltz` ($E_{\text{law}}$ only, uniform L2) | `+0.9292 ± 0.0027` | `+0.9644` | **`+0.9059`** | `+0.9396` | — |
| **`5a_cofed_invariance_cnn`** *(co-fed distant-pair inv.)* | **`+0.9176 ± 0.0045`** | **`+0.9601`** | `+0.8912` | **`+0.9295`** | **`+0.0059`** |
| `5b_cofed_invariance_PERM` *(null)* | `+0.9117 ± 0.0036` | `+0.9581` | `+0.8877` | `+0.9222` | — |
| **`3a_inject_E_into_X_cnn`** *(direct `[X, phi_E(X)]`)* | **`+0.9164 ± 0.0032`** | **`+0.9583`** | **`+0.8938`** | `+0.9263` | **`+0.0084`** |
| `3b_inject_E_into_X_PERM` *(null)* | `+0.9080 ± 0.0058` | `+0.9539` | `+0.8899` | `+0.9156` | — |
| `4a_pool_DE_into_D_cnn` *(pooled $D \cup D_E$)* | `+0.9138 ± 0.0039` | `+0.9569` | `+0.8905` | `+0.9240` | `-0.0019` |
| `4b_pool_DE_into_D_PERM` *(null)* | `+0.9157 ± 0.0046` | `+0.9576` | `+0.8902` | `+0.9270` | — |
| `4c_seq_pretrain_DE_cnn` *(forgetting control)* | `+0.9057 ± 0.0047` | `+0.9548` | `+0.8887` | `+0.9127` | — |
| `2_pure_D_cnn` *(Pure $D$ DeltaResNet)* | `+0.9035 ± 0.0051` | `+0.9528` | `+0.8828` | `+0.9123` | — |

---

## Experiment 2 — Real Human DNA (`HepG2 + K562` lentiMPRA + `CAGI5 15,341` Zero-Shot SNVs, 2 Seeds)

Strict cross-cell canonical-RC zero-leakage fold split (`train = 50,000` [25k HepG2 + 25k K562], `val = 17,074`, `test_HepG2 = 6,843`, `test_K562 = 10,583`, `shared Δ(K562−HepG2) = 1,515`, `CAGI5 = 15,341` ref-verified SNVs across 12 elements, 0/12 overlap; `E = TFin3D atlas_v03` 160 unique human TFs; seeds `17, 18`; [`run_dna_e_to_d_test.py`](run_dna_e_to_d_test.py)):

| Arm | `HepG2 R²` | `K562 R²` | `Δ(K562−HepG2) r` | `CAGI5 all r` (15.3k) | `CAGI5 mean12 r` | `CAGI5 sig r` | Real vs. Shuffled Null (`ΔCAGI5 r`) |
|---|---:|---:|---:|---:|---:|---:|---:|
| **`2a_inject_E_into_X`** *(direct `[X_4, E_160]`)* | **`+0.5730`** | **`+0.5919`** | **`+0.5964`** | **`+0.3901`** | **`+0.4214`** | **`+0.4776`** | **`+0.0628`** |
| `2b_inject_E_into_X_SHUFFLED` *(null)* | `+0.5326` | `+0.5485` | `+0.5815` | `+0.3273` | `+0.3716` | `+0.4047` | — |
| `5a_cofed_multiassay_Dvitro` *(co-fed aux head)* | `+0.5305` | `+0.5417` | `+0.5769` | `+0.3564` | `+0.3854` | `+0.4462` | **`+0.0368`** |
| `5b_cofed_multiassay_SHUFFLED` *(null)* | `+0.5331` | `+0.5470` | `+0.5849` | `+0.3196` | `+0.3645` | `+0.4073` | — |
| `4_seq_pretrain_DE` *(pretrain $\to$ FT)* | `+0.5410` | `+0.5527` | `+0.5877` | `+0.3504` | `+0.3786` | `+0.4431` | *(high seed var: 0.390 / 0.311)* |
| `6_cofed_cycle0_plus_Dvitro` *(C0 + aux head)* | `+0.5305` | `+0.5422` | `+0.5892` | `+0.3282` | `+0.3724` | `+0.4117` | — |
| `3a_pool_DE_into_D` *(pooled $D \cup D_E$)* | `+0.5395` | `+0.5488` | `+0.5804` | `+0.3237` | `+0.3731` | `+0.3998` | `+0.0070` |
| `3b_pool_DE_into_D_SHUFFLED` *(null)* | `+0.5303` | `+0.5461` | `+0.5832` | `+0.3167` | `+0.3588` | `+0.4079` | — |
| `1_pure_D_legnet` *(Pure $D$, 4-ch ACGT)* | `+0.5351` | `+0.5466` | `+0.5900` | `+0.2994` | `+0.3484` | `+0.3842` | — |

---

## Next Discriminating Question (Immediate Follow-Up)

- **Why did `[X_4, E_160]` work so cleanly at `50k` DNA (`0.3901` CAGI5 vs `0.2994` pure `D`)?** Because `E_160` provides exact precomputed `15-bp` sensory features alongside raw `ACGT` (`X_4`), avoiding both label poisoning (no fake $Y_E$) and capacity starvation (no auxiliary reconstruction tax on a 96-ch stem), while `BatchNorm + AdamW` suppresses uninformative/shuffled channels automatically (`2b_SHUFFLED` paid only `-0.0025 R²` on HepG2 and `+0.0019` on K562).
- **Scale & Bitter-Lesson Crossover Test (Pending):** Test `2a_inject_E_into_X` (`[X_4, E_160]` + `ThermodynamicStericLayer` $E_{\text{law}}$) at full `124.8k` canonical-RC `HepG2 + K562` (12 epochs, `c=128`, 3 seeds) directly against `flagship` `3× StatMech160TF` (`CAGI5 r = 0.4631`, `ΔKH r = 0.6790`) and across an $N$-sweep (`5k → 25k → 125k`) to verify whether simple direct input injection `[X, E(X)]` matches or beats complex bolted-on `StatMech160TF` adapters with zero custom adapter engineering!
