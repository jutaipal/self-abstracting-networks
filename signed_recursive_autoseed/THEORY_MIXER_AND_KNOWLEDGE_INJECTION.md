# Mathematical Theory of the Mixer Solution Space, Local-Variant vs. Global-Expression Decoupling, and Existing Knowledge Injection (EKI)

**Formal Verification:** [MixerKnowledgeInjectionTheory.lean](proofs/MixerKnowledgeInjectionTheory.lean) — verified in **Lean 4.16.0** (`leanprover/lean4:v4.16.0`, zero `sorry`, zero `admit`, standard axioms `[propext, Quot.sound]` only).  
**Empirical Pilot & Verification:** [solve_mixer_solution_space_pilot.py](solve_mixer_solution_space_pilot.py), [verify_mixer_knowledge_injection_theory.py](verify_mixer_knowledge_injection_theory.py).  
**Related Formal Theory:** Complements `ParallelEKITheory.lean` (external convex fusion of orthogonal EKI pillars) by analyzing *within-sequence* multi-scale attribution geometry.

---

## 1. Setup & Genomics Analogy

Consider a discrete sequence $x = (x_1, \dots, x_L)$ spliced from distinct styles or regulatory programs $c \in \{1, \dots, K\}$ with physical note/base proportions $\pi \in \Delta^{K-1}$ and block length $B$:

- **Local $k$-mer / short-window classification ($L_{\text{loc}} \in \{4, 8, 16\}$)** corresponds to **local cis-regulatory motifs / sequence variants**.
- **Full-piece classification ($L_{\text{glob}} = 64$)** corresponds to **total gene expression / global phenotype**.
- **Exact DeepLIFT (`Rescale` rule)** decomposes any global logit change relative to neutral baseline $x_0$ into exact additive per-position attributions:
  $$z_c(x) - z_c(x_0) = \sum_{t=1}^{L} \phi_c(t)$$

---

## 2. Compiler-Verified Theorems (Lean 4.16.0)

| # | Lean 4 Theorem | Mathematical Statement | Consequence for Algorithm & Knowledge-Injection Design |
| :-: | :--- | :--- | :--- |
| **1** | `deeplift_exact_splice_delta` | Replacing locus $S \subseteq \text{Fin } L$ shifts global DeepLIFT-conserved logit by $\sum_{t \in S}(\phi'(t) - \phi(t))$. | Gives exact linear sensitivity of global expression to localized motif edits without retraining. |
| **2** | `trojan_super_enhancer_flip` | If $\sum_{t \in S}[(\phi'_B - \phi_B) - (\phi'_A - \phi_A)] > z_A(x) - z_B(x)$, global prediction strictly flips $A \to B$ regardless of total length $L$. | Predicts **Super-Enhancer Hijacking**: a tiny high-attribution variant flips an overwhelming physical majority. |
| **3** | `stealth_camouflage_blind_spot` | If real class-$B$ blocks drawn from the low-attribution tail satisfy $\phi_B(t) - \phi_A(t) \le \text{cap}_B$ with $m_B \cdot \text{cap}_B < m_A \cdot \text{floor}_A$, then $z_B < z_A$. | Predicts **Stealth Blind Spots**: E2E models relying on sparse shortcuts are provably blind to 50% physical class-$B$ content lacking top super-enhancers. |
| **4** | `multiscale_decoupling_mosaic` | Intact blocks of length $B$ can each have strictly positive local class margins ($> 0$) while summing to exact global indifference ($z_A = z_B$) at full length $L$. | Explains why **local motif integrity** and **global uncertainty** are independently controllable via block length $B$ vs. DeepLIFT neutralization. |
| **5** | `bounded_eki_caps_trojan_shift` | Bounding per-position attribution $|\phi(t)| \le M$ caps any $m$-position splice margin shift by $4mM$; if background margin $> 4mM$, **no** $m$-position Trojan flip exists. | **EKI Design Law A:** Enforce strict per-position attribution bounds so no single $k$-mer can hijack global output. |
| **6** | `distributed_eki_eliminates_stealth_blind_spot` | Distributing floor credit $\text{eki}_B(t) \ge c_{\min} > 0$ across *all* genuine class-$B$ motifs (with non-negative background) guarantees global signal $\ge m_B \cdot c_{\min}$. | **EKI Design Law B:** Signed Autoseed / Layer-Cake additive motif densities cover the whole class rather than greedy E2E shortcuts. |

---

## 3. Empirical Verification & Critical Failure Mode Discovered

Tested on strict song-level train/test splits of **Mozart** (`35/10`), **Vivaldi** (`28/8`, similar pair), and **8-Bit Arcade / Dig Dug** (`22/7` with `digdug.mid` held 100% unseen, distinct class):

1. **Pilot Discovery (`solve_mixer_solution_space_pilot.py`):**
   - DeepLIFT Top-20% positive attribution concentration: Mozart `54.0%`, Vivaldi `59.2%`, **Arcade `82.2%`** (`93.7%` on unseen `digdug.mid`).
   - **Theorem 2 confirmed:** `12.5%` random Dig Dug edit leaves `P(Arcade) = 0.011`; **`12.5%` DeepLIFT Super-Enhancer** flips pure Mozart (`0.009`) to **`0.624` (`57×`!)**, and `25%` hits **`0.991`**.
   - **Theorem 3 confirmed:** At exact 50/50 physical note count, high-attribution Arcade gives **`P(Arcade) = 0.974`** while low-attribution real Arcade gives **`0.0001`** (`70%` Mozart / `30%` Vivaldi).
   - **Self-Abstraction (Layer-Cake v0.1.8, held-out `R² = 0.512`, `k = 2` rules):**
     $$\widehat{P_{\text{E2E}}(\text{Arcade}) - \pi_{\text{Arcade}}} = -0.193 \cdot \pi_{\text{Arcade}} + 0.1035 \cdot \max_{8\text{-mer}} \phi_{\text{DeepLIFT}}(\text{Arcade})$$

2. **Theorem 5 & 6 Cure Verification (`verify_mixer_knowledge_injection_theory.py`):**

| Model (Strict Song-Split Test) | Pure AUC (`↑`) | 2:4:4 KL (`↓`) | 12.5% Trojan `P_Arc` *(true `0.125`)* | 50% Stealth `P_Arc` *(true `0.500`)* | Top-20% Conc. (`↓`) |
| :--- | :---: | :---: | :---: | :---: | :---: |
| **Baseline Pure E2E** (1D-CNN) | `0.8015` | `3.363 b` | `0.616` *(hijacked)* | `0.000` *(blind)* | `74.1%` |
| **`KI-1`: Bounded Distributed Autoseed EKI** | **`0.8198`** | `1.358 b` | **`0.201`** *(near-ideal!)* | **`0.327`** *(rescued!)* | **`20.0%`** |
| **`KI-2`: Jointly-Trained E2E + EKI Hybrid** | `0.7943` | **`1.161 b`** | `0.502` *(CNN shortcut!)* | `0.005` *(CNN shortcut!)* | `84.1%` |

### Crucial Negative / Failure Finding (Why `KI-2` Failed Where `KI-1` Succeeded)
Naively training an E2E CNN branch *jointly* with a knowledge-injected EKI branch (`KI-2`) still lets gradient descent cheat through the unconstrained CNN filters (`Top-20% Conc = 84.1%`, `Trojan = 0.502`, `Stealth = 0.005`), violating Theorem 5's global ceiling hypothesis. **Consequence for Knowledge Injection:** Bounded Autoseed / Layer-Cake features must be **fitted and anchored first (Crystal-First)** or combined via an **external convex gate** (as in `ParallelEKITheory.lean`), rather than drowned out by unconstrained end-to-end SGD.

---

## 4. Confounder Ablation & Musical-Manifold Constrained Mixing

Testing **pure pitch intervals (`ch 0..14`)** vs. **rhythm/rest/register context (`ch 15..20`)** exposed an essential distinction between *spurious context shortcuts* and *genuine sparse causal motifs*:

- **Context-only (`ch 15..20`, zero melody)** reached `AUC = 0.828` and drove most of the unconstrained `12.5%` Trojan hijack (`0.106 → 0.422`), whereas **pure pitch intervals (`ch 0..14`)** blocked single-locus Trojan hijacking (`0.005 → 0.020`) while preserving the full `50%` Stealth separation (`0.983 → 0.000`).
- **Musical-Manifold Constrained Mixing (`solve_musical_manifold_mixer.py`):** Restricting mixing strictly to intact tonal 1-bar phrases locked to a real C-major chord progression (`100%` in-key, `69–84%` chord landing, positive Q→A coherence `+0.09..+0.22`, zero De Bruijn token-chopping) under pure-pitch-only classifiers still cleanly solves:
  - **Exact `2:4:4`:** `Pure-Pitch E2E = [0.171, 0.432, 0.397]` (`InKey = 100%`, `ChordLand = 84.4%`),
  - **Global-Cancel / Local-Intact:** `L=8: 0.723` while `L=64: 0.428`,
  - **50% Stealth vs. 50% Explicit (identical 50/50 bar schedule & chords):** `Pure-Pitch E2E` jumps **`50×`** (`0.015 → 0.744`), while `KI-1` rescues the Stealth piece **`19×`** (`0.289` vs. `0.015`).

