# Protocol: 3D Steric Filter Overlap, Flanking Weak Sites, and Variant-Effect Clutter

**Branch:** `vep-3d-steric-clutter` (branched from `vep-game-benchmarks` at `35e0b63`)  
**Structural prior source:** `jutaipal/TFin3D` branch `pfmc2-homology-transfer` (commit `dbe14e1489dad68140e7c5ec818bfef09a5ec21e`; 159 clean calibrated human motifs / 121 TFs across Tiers 1–3).

---

## 1. Scientific Hypothesis

We test whether a substantial fraction of **neutral-background / flanking variant-effect clutter** and **causal SNV compression** in standard sequence-to-expression models is caused by **unphysical filter-overlap rules**:

1. **Unphysical overlapping k-mer superposition:** Standard 1D CNNs and unconstrained motif-scan layers (e.g. `conv1d` + `ReLU`/`SiLU`/sum/`logsumexp` pooling without steric competition) represent regulatory motifs and their flanks as dense superpositions of short or shifted overlapping filter activations that fire simultaneously on the same nucleotides—sites that **cannot physically be co-occupied at the same time**.
2. **CLT suppression hides the error on whole sequences, not on 1-bp SNVs:** On total-sequence activity prediction, zero-mean local errors from overlapping weak flanking and background sites cancel across sequence length by the Central Limit Theorem (CLT), preserving high `seq_total` $r$. Under a **1-bp SNV**, CLT cancellation disappears: one base change perturbs many overlapping windows and filters simultaneously, creating large local clutter $\Delta \hat y$ in neutral/flanking regions while smearing and compressing causal $\Delta \hat y$.
3. **1D vs. 3D overlap geometry (`TFin3D` / `PFMC2`):**
   - **No overlap rule** allows impossible shifted flanking halos of the same TF and colliding TFs on the same face of the DNA helix.
   - **Naive 1D PFM non-overlap** over-excludes real biological co-binding: two TFs whose 1D PFM windows overlap can bind simultaneously when they sit on **opposite faces of the B-DNA helix** ($\Delta\phi \approx 180^\circ$, ~5 bp offset) or in **opposite grooves** (e.g. minor-groove HMG/SOX vs. major-groove ETS/Homeodomain).
   - **Specific spacing/orientation dimers** (grazing-distance 3D cooperativity) generate **motif-width composite activations** of 3D-compatible binding poses—not short overlapping k-mers stacked on the same bases.
   - **3D steric competition** derived from `PFMC2` cylindrical coordinates (`Row 17`: `pfm_position`, `phi_deg`, `r_A`; B-DNA $3.4\text{ Å/bp}$ rise and $+360/10.5^\circ\text{/bp}$ twist; `Rows 9–12` major/minor groove base H-bonds) defines a translation-invariant helical clash kernel $C[m_1, s_1, m_2, s_2, \Delta p]$ that forbids impossible same-face/shifted-flank clashes while permitting opposite-face/groove co-binding and spacing/orientation dimers.

### Competing Alternative Hypothesis (Falsification Criteria)
Clutter and SNV compression could instead be dominated by **finite-sample overfitting / weak-threshold noise fitting on isolated background positions** rather than overlap rules. The hypothesis is **refuted or bounded** if:
- Neutral clutter on `neutral_flank_clash` is no worse than on `neutral_distant`,
- Unconstrained short k-mer CNNs show no higher CLT cancellation ratio or overlap multiplicity than motif-width models, or
- Enforcing 1D/3D steric occupancy fails to reduce neutral clutter, sign-flip rate, or SNV compression without sacrificing `seq_total` $r$.

---

## 2. Diagnostic Extensions to `benchmarks/vep_game/`

All extensions preserve backward compatibility and exact native vs. GAME HTTP equivalence (`max_diff < 1e-6`):

1. **Flank-stratified neutral SNVs (`var_feature.neutral_clutter.by_stratum`)**:
   - `flank_clash`: 1-bp chance-gain-filtered neutral mutations inside the 3D-clashing flank neighborhood of an occupied active site (or within $\pm(W-1)$ bp when 3D geometry is absent).
   - `flank_compatible`: 1-bp neutral mutations on the opposite face / non-clashing flank of an active site (where 3D co-binding is sterically permitted).
   - `distant`: 1-bp neutral mutations far ($> W$ bp) from any inserted active site.
2. **CLT cancellation ratio (`clt_cancellation`)**:
   For each keep-sites background redraw kind $k$ (`uniform_keep_sites`, `dinuc_keep_sites`, `markov_keep_sites`), compare the extrapolated sum of independent local per-base neutral-SNV clutter variances across background bases $L_{\text{bg}}$ against the actual whole-sequence background-redraw variance:
   $$\text{clt\_ratio}_k = \frac{L_{\text{bg}} \cdot \mathbb{E}[\Delta \hat y_{\text{neutral}}^2]}{\mathbb{E}[(\hat y_{\text{redraw},k} - \hat y_{\text{orig}})^2] + \varepsilon}$$
   Values $\gg 1$ (or large local SNV RMS relative to sequence redraw RMS) indicate local overlapping-filter clutter that cancels across the sequence length.
3. **Active filter-overlap multiplicity** (model-side diagnostic):
   Mean number of simultaneously active `(filter, strand, offset)` events whose footprints cover the same nucleotide (or lie inside the same 3D clash neighborhood), plus correlation between per-variant local overlap multiplicity and $|\Delta \hat y_{\text{neutral}}|$.

---

## 3. Two-Track Evaluation Plan

### Track 1 — Controlled 3D-Steric Toy (`PFMC2-3D-VEP`, CPU-runnable)
Built directly from `TFin3D`'s clean calibrated `PFMC2` atlas (no external downloads):
- **Motif panel:** Representative human `PFMC2` motifs spanning major-groove (Ets, Homeodomain, Nuclear receptor, Forkhead, bZIP, IRF, POU) and minor-groove (HMG/SOX) families, with power-law frequencies & amplitudes plus inactive null decoys (`rare_strong`, `common_strong`, `rare_weak`, `common_weak`, `null`).
- **Physical 3D ground truth (Boltzmann competitive occupancy):**
  - Every candidate placement $(m, s, p)$ has binding energy $E_{m,s,p} = \alpha_m \cdot (\text{PWM\_score}_{m,s,p} - \tau_m)$ and global 3D B-DNA COM coordinates derived analytically from `PFMC2` Row 17 (`pfm_position`, `phi_deg`, `r_A`) and strand orientation.
  - Pairwise 3D steric clash matrix $C[m_1, s_1, m_2, s_2, \Delta p]$: two placements clash if their 3D COM Euclidean distance $d_{3\text{D}} < d_{\text{clash}}$ OR they share direct base H-bonds in the same groove at the same nucleotide. Shifted self-flanks ($\Delta p = \pm 1 \dots \pm 4$) automatically clash in 3D.
  - Includes **opposite-face / opposite-groove co-binding** (overlapping 1D windows with $d_{3\text{D}} \ge d_{\text{clash}}$, non-clashing) AND a small set of **grazing-distance spacing/orientation cooperative dimers** (producing motif-width composite activations).
  - Exact/converged damped competitive occupancy $p \in [0,1]$ ensures total occupancy over every clashing clique is $\le 1$; sequence expression is $y = \sum_{m,s,p} w_{m,c} p_{m,s,p} + \sum_{\text{dimer } d} w_{d,c} p_{d}^{\text{coop}} + \epsilon$.
  - **Simulator limitation (explicit):** Uses an ideal straight B-DNA axis ($3.4\text{ Å/bp}$, $34.2857^\circ\text{/bp}$), a parametric DBD clash diameter $d_{\text{clash}}$ (rather than full-atom PDB steric envelopes), and converged mean-field/cavity competitive occupancy rather than an exponential-state full 3D transfer matrix.
- **Six matched model families** (multi-seed, identical train/val/test splits, reporting wall-clock time, peak RAM, parameter count, and all 4 VEP cells):
  1. `short_kmer_cnn` — 2-layer overlapping short-filter CNN ($W = 5$, unconstrained ReLU + pooling): tests the unphysical overlapping k-mer superposition regime.
  2. `motif_unconstrained` — motif-width CNN ($W = 14$, unconstrained `conv1d + logsumexp`, no steric competition): isolates motif width without overlap rules.
  3. `motif_1d_steric` — thresholded motif-width filters + naive 1D footprint non-overlap competition: kills weak flanks and 1D overlaps, testing whether 1D over-excludes real opposite-face co-binding.
  4. `motif_3d_pfmc2` — motif-width filters + **3D steric competition** using supplied `PFMC2` helical geometry (plus grazing-distance cooperative interaction); explicitly documented as **structural-prior-informed** (evaluated both with de novo learned PWMs + 3D pose prior, and with supplied `PFMC2` PWMs + 3D prior as an upper-bound reference).
  5. `motif_3d_learned` — **de novo** motif-width filters + **learned 4-scalar 3D helical pose** $(\text{pos}_m, \phi_m, r_m, R_m)$ per filter (no `PFMC2` coordinates supplied; tests autonomous discovery under 3D physical inductive bias).
  6. `san_net_matrix` & `san_net_matrix_3d` — `self-abstracting-networks` matrix-revision `Net` baseline (`method='G'`), evaluated both unconstrained and coupled with 3D steric occupancy.

### Track 2 — Standard `PWM500-VEP`, `feature_kept` (Sahu/DREAM), and Raw `exp_dream_demo`
Tests whether the same overlap-rule effects hold when the ground truth is **not** generated by a 3D steric simulator (standard additive/max `PWM500-VEP` independent & collinear, exact-word `feature_kept` Sahu/DREAM, and real experimental yeast DREAM expression).
- Run a CPU-sized pilot on accessible bundles and provide a reproducible multi-seed GPU runner for full-scale training; explicitly record any external dataset track pending download/GPU compute.

---

## 4. What Each Method Sees (Transparency Table)

| Model | Supplied PWMs? | Supplied 3D geometry? | Overlap rule |
|---|---|---|---|
| `short_kmer_cnn` | No (de novo) | No | None (overlapping $W=5$ k-mers) |
| `motif_unconstrained` | No (de novo) | No | None (independent `logsumexp`) |
| `motif_1d_steric` | No (de novo) | No | Naive 1D footprint exclusion |
| `motif_3d_learned` | No (de novo) | No | Learned 4-scalar 3D B-DNA helical pose |
| `motif_3d_pfmc2_prior` | No (de novo PWMs) | Yes (`PFMC2` 3D coords) | Fixed `PFMC2` 3D helical steric kernel |
| `motif_3d_pfmc2_full` | Yes (`PFMC2` PWMs, fixed/fine-tuned) | Yes (`PFMC2` 3D coords) | Fixed `PFMC2` 3D helical steric kernel (prior reference) |
| `san_net_matrix` | No (de novo) | No | None + matrix-revision peer graph |
| `san_net_matrix_3d` | No (de novo) | No (learned 3D pose) | Learned 3D helical steric + matrix-revision peer graph |
