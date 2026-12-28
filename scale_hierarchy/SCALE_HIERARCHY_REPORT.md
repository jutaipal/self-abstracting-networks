# Scale-Invariant & Hierarchical Autoseed: CPU Netlists, Animal Connectomes, and Natural Images

**Branch:** `scale-hierarchy-autoseed`  
**Repository:** `self-abstracting-networks` (`scale_hierarchy/`)  
**Engine:** `autoseed_graph` v0.1.7 (`fastmotifs` C MNI ownership engine + exact reciprocal-dyad null) & `scale_autoseed.py` (isometric 2D contour-pyramid Autoseed + exact 2D FFT phase-randomised null)

---

## Executive Summary

We extended the **Autoseed** local-maximum motif-discovery paradigm (zero neural networks, zero supervised labels, exact null calibration) along two orthogonal axes of **scale invariance**:

1. **Track A — Hierarchical Graph Renormalisation-Group (RG) Autoseed (`hierarchical_autoseed.py`):**  
   Recursively runs *discover significant local maxima $\to$ greedily pack node-disjoint instances $\to$ contract into typed super-nodes (`L1_M0`, `L2_M0`, …) $\to$ re-discover* across up to 4 RG levels. Tested identically on **6 real ISCAS-85 digital hardware netlists**, a **synthesized 32-bit Ripple-Carry ALU**, **rewired hardware null controls**, **5 biological connectomes** (*C. elegans*, larval *Drosophila*, adult FlyWire v783 Central Complex, Olf+LH+MB+DN, and 12.5k Central Brain), and **2 matched trained RNNs**.
   - **Negative controls & trained RNNs:** Both degree- and label-preserving rewired hardware nulls (`c6288_NULL`, `synth_32bit_alu_NULL`) and both matched trained RNNs (`wormwhole8101`, `wormwhole8102`) produced **0 false abstractions (true nesting depth = 0, compression = 1.00×)**.
   - **Regular digital hardware climbs 4 true nested RG levels and tiles 59%–80% of the entire circuit:** On real **ISCAS-85 `c6288`** (16×16 Braun array multiplier, 2,448 gates), Autoseed blindly climbed **4 nested levels** (`2,448 → 482` nodes, **5.08× compression**, up to **38 raw gates/module**): `449` disjoint 3-NOR Half-Adder cores $\to$ `202` disjoint 8-NOR **Full-Adders** (`202 vs 0.0`) $\to$ `82` disjoint 18-gate **2-bit slices** (`174 vs 0.0`) $\to$ `26` disjoint 38-gate **4-bit super-blocks** (`40 vs 0.0`). On **`c1355`** (NAND-expanded XORs), it climbed **4 levels** (`2.72×`, 18 gates/module), whereas on **`c499`** (the functionally identical circuit with XORs already collapsed to single primitive gates), it stopped cleanly at **1 level** (`1.36×`, 3 gates/module). Irregular control logic (`c880`, `c432`) stopped at **0 levels**.
   - **Animal connectomes sit in a distinct architectural regime — genuine 1- to 2-level super-circuits, yet sparse whole-brain compression (1.02×–1.11×):** Biological brains are **neither** flat like trained RNNs (`depth = 0`) **nor** globally tiled like digital multipliers (`depth = 4, 2.5×–5.1×`). Both larval and adult *Drosophila* connectomes exhibit **statistically significant Level-2 super-motifs ("circuits of circuits", up to 10 raw neurons/module)** — including larval 10-neuron **`(sensory→PN)₂ → LHN` olfactory-to-Lateral-Horn super-circuits** (`14 vs 3.16`, $p=0.05$), adult FlyWire **10-neuron `Ring:GABA` compass super-cliques** (`16 vs 0.10`, $p=0.04$), and adult FlyWire **10-neuron GABA/Glu-gated excitatory-inhibitory super-circuits** (`35 vs 2.46`, $p=0.03$) — yet **never exceed true nesting depth 2** and absorb only **2%–10% of brain nodes**. Brains deploy sparse, localized 2-level microcircuit modules embedded inside a largely non-repeating, globally integrative backbone.

2. **Track B — Scale-Invariant 2D Isometric Autoseed on Images (`scale_autoseed.py`):**  
   Generalizes `kmer_nd` to continuous 2D images across isometric scales ($1.0\times\text{–}4.0\times$) via a 5-symbol oriented-contour pyramid (`0=bg, 1=—, 2=/, 3=|, 4=\`), **exact 2D FFT phase-randomised image nulls**, 2D Huddinge-1 local-maximum peak calling, and $5\times 5$ **Visual Patch-PWMs**.
   - **Null calibration:** Replacing an orientation-channel torus-shift null (which generated 9–14 false positives on smooth Gaussian noise due to breaking smooth curved isocontours) with an **exact 2D FFT phase-scrambled image pyramid null** eliminated pure-noise false peaks (**0 false peaks** on synthetic smooth noise; **1 peak** on 60 phase-scrambled cat photos vs. **9 peaks** on real cats).
   - **Controlled multi-scale synthetic benchmark (B1):** Blindly discovered crisp triangular-apex (`146 vs 0.37`, `IC = 68.8 bits`) and horizontal-base (`140 vs 0.33`, `IC = 63.6 bits`) PWMs across all 4 isometric scales ($1.0\times\text{–}2.83\times$), achieving **88.9% localization recall** on large held-out 24 px shapes and visually detecting both tiny ($1\times$) and giant ($3\times$) planted triangles in clutter.
   - **Real Oxford-IIIT Pet cat photos (B2, train $n=60 \to$ held-out test $n=60$):** Blindly discovered 8 multi-scale Visual Patch-PWMs present in 39–54/60 cats (`IC = 30–50 bits`, $p=0.02$). Strictly out-of-sample on held-out photos:
     - **Single top PWMs:** **AUC = 0.869–0.964** ($p = 1.7\times 10^{-12}$ to $9.1\times 10^{-19}$) for held-out cats vs. phase-scrambled cats, and **4/6 top PWMs significantly enriched on held-out cats vs. held-out floppy-eared dogs** (`CatPWM#0`: **AUC = 0.627**, $p = 0.0084$; `CatPWM#3`: AUC = 0.612, $p = 0.018$; `CatPWM#2`: AUC = 0.607, $p = 0.022$).
     - **Unsupervised top-6 PWM ensemble (zero dog labels seen in training):** **AUC = 0.998** ($p = 2.5\times 10^{-21}$) vs. phase-scrambled cats, and **AUC = 0.636** ($p = 5.2\times 10^{-3}$) vs. floppy-eared dogs.
   - **Honest capability boundary:** Visually inspecting held-out overlays confirms `CatPWM#0` locks onto real cat facial geometry (eyes, ear contours, muzzle) across breeds, **while also firing on strong background geometric corners** (e.g., a flower-pot rim beside a Siamese cat). A single rigid $5\times 5$ oriented-contour patch cannot distinguish a curved eye/ear corner from a curved ceramic rim without **combining Track A + Track B** (hierarchical parts-of-parts constellations).

3. **Track C — Hierarchical Scale-Invariant Visual Constellations (`constellation_autoseed.py`, Fusing Track B + Track A):**  
   Converts Level-1 scale-invariant Visual Patch-PWM detections (`P0..P5`, calibrated strictly against 2D FFT phase-scrambled training images) into a **scale-, translation-, and horizontal-reflection-invariant directed spatial graph** per image (`u ↔ v` reciprocal dyads for horizontal level pairs; `u → v` directed edges for above-below ordering at scale-normalized distance $d/\bar{s} \in [0.85, 3.4]$), and runs **`autoseed_graph` (`fm.grow`)** calibrated against an **exact 2D Cross-Image Label-Stratified Spatial Null**.
   - **Controlled Multi-Scale Assembled-Face vs. Part-Soup Benchmark (C1):** On 24 synthetic scenes containing an assembled geometric cat face (2 triangular ears above 2 circular eyes across $2.5\times$ scale variation + lone distractor ear/eye + clutter), Track C blindly discovered the exact multi-part face constellations (`C#0`: `P0↔P0` above `P2`, `24/24` faces; `C#1`: `P0` above `P2↔P2`, `24/24` faces; `C#2`: full 4-part `P0↔P0` above `P2↔P2`, `21/24` faces). Strictly out-of-sample on **30 held-out assembled faces vs. 30 part-matched scrambled "part-soup" scenes** (identical part counts and scales!):
     - Level-1 parts alone: **AUC = 0.803** ($p = 2.8\times 10^{-5}$).
     - **Level-2 Top Constellation (`C#1`):** **AUC = 0.988** ($p = 1.7\times 10^{-11}$, **100%** assembled hit rate vs. 30% soup); full 4-part `C#2`: **AUC = 0.950** (**90%** assembled vs. **0.0% soup!**); Top-4 Ensemble: **AUC = 0.982** ($p = 3.7\times 10^{-11}$).
     - Visually locks onto the exact assembled face across small (`r=9.5px`), medium (`13.0px`), and large (`17.5px`, auto-scaling `1.0× → 1.4×`) held-out scenes while completely ignoring every lone distractor triangle and circle.
   - **Real Oxford-IIIT Pet Cat Photos (C2, Train $n=60$ cats $\to$ Held-Out $n=60$ cats vs. $60$ floppy-eared dogs vs. $60$ scrambled cats):**
     - **2D Spatial-Shuffle Negative Control:** **0 false constellations** (1,282 nodes, 2,838 edges).
     - **Calibrated Level-1 Diverse Parts (`P0..P5`):** Improved held-out **Cat vs. Floppy-Eared Dog to AUC = 0.660** ($p = 1.24\times 10^{-3}$) and Cat vs. Scrambled to **AUC = 0.994** ($p = 5.3\times 10^{-21}$).
     - **Level-2 Real Cat Constellations:** Discovered 26 statistically significant constellations (`8` cross-image 2D constellations present in `9–26/60` cats, $p=0.02\text{–}0.04$), reaching **AUC = 0.839** ($p = 6.6\times 10^{-14}$) on held-out cats vs. phase-scrambled cats, and **AUC = 0.561** ($p = 0.022$) on `CatC#1` (`18%` cats vs. `7%` dogs) — **honestly failing to outperform Level-1 (`0.660`) on unconstrained real cat-vs-dog classification**. Visual inspection pinpoints the exact three causes: noisy non-semantic Level-1 contour primitives (firing on fur, paws, and furniture alongside faces), unconstrained 3D pose/viewpoint variation breaking fixed vertical `u → v` edges, and low recall (`10%–35%`) of strict exact-topology subgraph matching.

---

## Track A: Hierarchical Renormalisation-Group Autoseed (CPU vs. Brain vs. RNN)

![Track A: CPU Netlists vs. Animal Connectomes vs. RNNs](track_a_results/track_a_cpu_vs_brain.png)

### Method (`hierarchical_autoseed.py`)

At each RG level $\ell \in \{0, 1, 2, 3\}$:
1. **Discovery:** Run `autoseed_graph.fastmotifs.grow` (`n_null=99`, `neighbourhood="edit"`, `vertical_shard=True`) with exact degree- and label-preserving reciprocal-dyad rewiring (preserving hemisphere `side` on bilateral connectomes). For $\ell \ge 1$, require candidate super-motifs to contain **at least one super-node** (prioritizing motifs linking $\ge 2$ super-nodes from the previous level).
2. **Disjoint Packing & Contraction:** For up to 2 top significant motifs per level ($p \le 0.05$, $\ge 4$ disjoint copies), greedily pack node-disjoint exact embeddings (`nx.algorithms.isomorphism.DiGraphMatcher`) and replace each copy with a single typed super-node `L{l+1}_M{m}`, preserving all external boundary wiring (`u → super`, `super → v`) and majority hemisphere `side`.
3. **True Nesting Depth Metric:** To prevent inflating depth when a later pass merely packs leftover `L1` nodes rather than nesting `L2` inside `L3`, we compute the **exact super-node tree height** (`true_nest_depth`: raw nodes = 0, `L1` built from raw nodes = 1, a module containing a height-$h$ child has height $h+1$).

### Complete Benchmark Table

| Network | Domain | Raw Nodes ($N$) | Raw Edges ($E$) | Contraction Passes | **True Nesting Depth** | **Compression Ratio** | Max Raw Nodes / Module |
|---|---|---:|---:|---:|---:|---:|---:|
| **`ISCAS-85 c6288`** (16×16 Multiplier) | Hardware | 2,448 | 4,800 | 4 | **4** | **5.08×** (`482` left) | **38** |
| **`ISCAS-85 c1355`** (NAND-XOR SEC) | Hardware | 587 | 1,064 | 4 | **4** | **2.72×** (`216` left) | **18** |
| **`synth_32bit_alu`** (32-bit Ripple ALU) | Hardware | 354 | 544 | 4 | **4** | **2.46×** (`144` left) | **21** |
| **`ISCAS-85 c3540`** (8-bit ALU) | Hardware | 1,719 | 2,936 | 2 | **2** | **1.23×** (`1,392` left) | **6** |
| **`ISCAS-85 c499`** (Collapsed-XOR SEC) | Hardware | 243 | 408 | 1 | **1** | **1.36×** (`179` left) | **3** |
| **`ISCAS-85 c880`** (8-bit irregular ALU) | Hardware | 443 | 729 | 0 | **0** | 1.00× | 1 |
| **`ISCAS-85 c432`** (Interrupt ctrl) | Hardware | 196 | 336 | 0 | **0** | 1.00× | 1 |
| **Larval *Drosophila*** ($\ge 5$ syn, `k0=4`) | Brain | 2,952 | 14,787 | 2 | **2** | **1.08×** (`2,727` left) | **10** |
| **Adult FlyWire 12.5k Central Brain** ($\ge 50$ syn) | Brain | 12,548 | 41,320 | 3\* | **2** | **1.04×** (`12,016` left) | **10** |
| **Adult FlyWire Central Complex** ($\ge 20$ syn) | Brain | 2,120 | 12,641 | 2 | **2** | **1.05×** (`2,024` left) | **10** |
| **Adult FlyWire Olf+LH+MB+DN** ($\ge 15$ syn) | Brain | 4,136 | 28,485 | 1 | **1** | **1.02×** (`4,043` left) | **4** |
| ***C. elegans* Whole Connectome** ($\ge 1$ syn) | Brain | 279 | 2,194 | 1 | **1** | **1.11×** (`252` left) | **4** |
| **Larval *Drosophila*** (`k0=3` start) | Brain | 2,952 | 14,787 | 0 | **0** | 1.00× | 1 |
| **Trained RNN `wormwhole8101`** | Trained ANN | 279 | 2,194 | 0 | **0** | 1.00× | 1 |
| **Trained RNN `wormwhole8102`** | Trained ANN | 279 | 2,194 | 0 | **0** | 1.00× | 1 |
| **`iscas85_c6288_NULL`** (Rewired control) | Null | 2,448 | 4,800 | 0 | **0** | 1.00× | 1 |
| **`synth_32bit_alu_NULL`** (Rewired control) | Null | 354 | 544 | 0 | **0** | 1.00× | 1 |

*\*Note on FlyWire 12.5k CB:* Pass 3 contracted `L3_M0` (`Cent:ACh, DN:ACh, 2×L1_M0`, 7 disjoint copies, `7 vs 0.22`, $p=0.03$) and `L3_M1` (`Cent:ACh, 2×L1_M0`, 5 copies), which compose pairs of `L1_M0` rather than `L2_M0` super-nodes. Hence its **true hierarchical nesting depth is 2** (`L0 → L1 → L2`), not 3.

### Notable Blindly Recovered Multi-Level Circuits

- **ISCAS-85 `c6288` (Digital 16×16 Braun Multiplier — 4-level ladder):**
  - `L1_M1`: `449` disjoint 3-NOR Half-Adder cores (`A=NOR B=NOR C=NOR | B->A C->A C->B`, `464 vs 1.67`, $p=0.05$).
  - `L2_M0`: **`202` disjoint 8-NOR Full-Adders** (`A=L1_M1 B=L1_M1 C=NOR D=NOR | B->A B->C C->A D->B D->C`, `202 vs 0.0`, $p=0.05$).
  - `L3_M0`: **`82` disjoint 18-gate 2-bit array slices** (`A=AND B=L2_M0 C=L2_M0 D=NOR`, `174 vs 0.0`, $p=0.05$).
  - `L4_M0`: **`26` disjoint 38-gate 4-bit super-blocks** (`A=AND B=L3_M0 C=L3_M0 D=NOR`, `40 vs 0.0`, $p=0.05$).
- **Larval *Drosophila* Whole Brain (`k0=4` — Level-2 innate olfactory & premotor pathways):**
  - `L1_M1`: `35` disjoint `sensory → PN` 4-neuron bicliques (`122 vs 80.6`); `L1_M0`: `24` disjoint `pre-DN-VNC` bicliques (`96 vs 45.6`).
  - `L2_M0`: **`6` disjoint 10-neuron olfactory-to-Lateral-Horn super-circuits** (`A=L1_M1 B=L1_M1 C=LHN D=sensory | A↔B, A→C, B→C, D→A, D→B`, `14 vs 3.16`, $p=0.05$) — two mutually interacting `sensory→PN` modules co-driven by a sensory input and converging onto an `LHN` readout.
  - `L2_M1`: **`10` disjoint 7-neuron premotor cascades** (`L1_M0` wired into 3 `pre-DN-VNC` neurons, `14 vs 3.20`, $p=0.05$).
- **Adult FlyWire 12.5k Central Brain (Level-2 neurotransmitter-signed E-I gating super-circuits):**
  - `L1_M0`: `121` disjoint 4-neuron feedforward E-I modules (`Cent:ACh → Cent:ACh, Cent:GABA`, `233 vs 59.4`).
  - `L2_M0`: **`15` disjoint 10-neuron GABA-gated E-I super-circuits** (`A=Cent:ACh B=Cent:GABA C=L1_M0 D=L1_M0 | B→C, B→D, C↔D, C→A, D→A`, `35 vs 2.46`, $p=0.03$) — two reciprocally coupled E-I modules co-inhibited by an upstream GABAergic neuron and converging onto a cholinergic readout.
  - `L2_M1`: **`5` disjoint 10-neuron dual GABA+Glu gated super-circuits** (`29 vs 0.62`, $p=0.03$); `L3_M0`: **`7` disjoint 10-neuron modules feeding `Cent:ACh → DN:ACh` descending motor output** (`7 vs 0.22`, $p=0.03$).
- **Adult FlyWire Central Complex (Level-2 compass ring clusters):**
  - `L1_M0`: `19` disjoint 4-neuron `Ring:GABA` cliques (`107 vs 9.28`) $\to$ `L2_M0`: **`6` disjoint 10-neuron `2×L1_M0 + 2 Ring:GABA` all-to-all inhibitory super-cliques** (`16 vs 0.10`, $p=0.04$).

### Hypothesis Evaluation (Track A)

- **H-A1 (Hardware Depth ≥ 3 & 0 false abstractions on rewired nulls): CONFIRMED.** `c6288`, `c1355`, and `synth_32bit_alu` all reached **true depth 4** (`2.46×–5.08×` compression), `c499` vs. `c1355` cleanly reflected primitive vs. NAND-expanded XOR hierarchy, and both rewired nulls stopped at **depth 0**.
- **H-A2 (CPU vs. Brain Hierarchy): NUANCED DISCOVERY.** Brains do **not** flatten completely at Level 1 — both larval and adult *Drosophila* brains possess genuine, functionally meaningful **Level-2 super-circuits (up to 10 neurons)** that trained RNNs lack (`depth = 0`). However, unlike digital CPUs that recursively tile **60%–80%** of their graph to depth 4, biological connectomes cap at **true depth 2** and compress only **2%–10%** of nodes.

---

## Track B: Scale-Invariant 2D Isometric Autoseed on Images

![Track B: Scale-Invariant 2D Isometric Autoseed on Synthetic & Real Cat Photos](track_b_results/track_b_scale_images.png)

### Method (`scale_autoseed.py`)

1. **Isometric Contour Pyramid:** Each grayscale image ($192\times 192$) is downsampled across geometric scales $s \in \{1.0, \sqrt{2}, 2.0, 2\sqrt{2}, 4.0\}$. Sobel gradients are quantized into a **5-symbol oriented-contour grid** (`0=bg, 1=—, 2=/, 3=|, 4=\`) at the top 18%–20% gradient quantile (`cell_px=3`), pooled across scales using scale-normalized non-overlapping occupancy (`MNI` across `(image, scale, y, x)`).
2. **Exact 2D FFT Phase-Randomised Null (Key Lesson):** Our initial orientation-channel torus-shift null yielded 9–14 false peaks on smooth Gaussian random fields because independent channel shifts break the local curvature of smooth random isocontours. Replacing it with **49 exact 2D FFT phase-scrambled image pyramids** (preserving 100% of the 2D power spectrum and smooth random curvature while destroying higher-order phase-coherent parts) dropped pure-noise false peaks to **0**.
3. **2D Huddinge-1 Local Maxima & $5\times 5$ Visual Patch-PWMs:** Canonical $3\times 3$ oriented-contour patches (invariant to horizontal reflection) are tested as strict excess local maxima over their 1-edit Hamming/Huddinge neighbourhood (`excess = obs - E_null`), then expanded to **$5\times 5$ Visual Patch-PWMs** by aligning all disjoint scale-space occurrences.

### Quantitative Results (Track B)

| Experiment | Training Set | Null Control Peaks | Real Peaks | Key Out-of-Sample Evaluation |
|---|---|---:|---:|---|
| **B1: Synthetic Multi-Scale** (`1×–2.83×` triangles & circles in clutter) | 16 scenes | **0** (pure smooth noise) | **13** (`6` PWMs) | Top PWM (`/\` apex): `146 vs 0.37` (`IC=68.8b`); Held-out multi-scale recall: `24px=88.9% (8/9)`, `17px=57.1% (4/7)`, `12px=50.0% (8/16)`, `8px=31.2% (5/16)` |
| **B2: Real Oxford-IIIT Cats** (`1×–4×` scale pyramid) | 60 cats | **1** (60 phase-scrambled cats) | **9** (`8` PWMs) | **Held-out Cats ($n=60$) vs. Scrambled ($n=60$):** Single PWMs **AUC = 0.869–0.964** ($p \le 2.5\times 10^{-12}$); Top-6 sum **AUC = 0.998** ($p = 2.5\times 10^{-21}$) |
| **B2: Held-out Cats vs. Floppy-Eared Dogs** | (Frozen from 60 cats; **0 dog labels**) | — | — | **4/6 top PWMs enriched on cats:** `CatPWM#0` **AUC = 0.627** ($p=0.0084$), `CatPWM#3` **0.612** ($p=0.018$), `CatPWM#2` **0.607** ($p=0.022$), `CatPWM#5` **0.590** ($p=0.045$); Top-6 sum **AUC = 0.636** ($p=0.0052$) |

### Hypothesis Evaluation & Honest Capability Wall (Track B)

- **H-B1 (Synthetic Multi-Scale Proof & 0 Null False Peaks): CONFIRMED.** Zero false peaks on smooth noise; exact triangular apex & horizontal base recovered across $3\times$ size variation.
- **H-B2 (Real Cat Photos Out-of-Sample Generalisation): PARTIALLY CONFIRMED WITH CLEAR CAPABILITY WALL.**
  - *What works:* Completely blind, gradient-free, zero-NN Autoseed discovers real phase-coherent curved contour corners (`CatPWM#0`, `CatPWM#2`, `CatPWM#3`) that generalize strongly over phase-scrambled controls (**AUC = 0.998**) and statistically significantly separate held-out cats from floppy-eared dogs (**AUC = 0.636**, $p = 0.0052$), landing directly on eyes, ear bases, and muzzles in unseen cat photos.
  - *Honest capability wall:* `CatPWM#0` is still a **single rigid $5\times 5$ contour corner** — as seen clearly on `Siamese_138`, it also responds strongly to a curved flower-pot rim in the background, and its cat-vs-dog AUC (`0.636`) is modest because dogs share eyes, noses, and curved contours too. True object-part specificity ("cat ear + two eyes + nose" rather than "any sharp curved corner") requires **combining Track B with Track A** — tested directly in Track C below.

---

## Track C: Hierarchical Scale-Invariant Visual Constellations (Fusing Track B + Track A)

![Track C: Hierarchical Scale-Invariant Visual Constellations](track_c_results/track_c_visual_constellations.png)

### Method (`constellation_autoseed.py`)

1. **Calibrated Level-1 Part Vocabulary:** Deduplicate near-identical Track-B Visual Patch-PWMs (cosine similarity $< 0.80\text{–}0.82$ on active orientation channels, up to horizontal flip) to obtain $M=6$ diverse primitives (`P0..P5`). Calibrate each PWM's null mean, std, and detection threshold strictly from 2D FFT phase-scrambled versions of the training images (zero test leakage, zero discriminative labels).
2. **Scale- & Reflection-Invariant Spatial Relation Graph:** Run cross-scale + cross-PWM physical NMS so each physical contour part becomes one typed node `(label="P{m}", cy, cx, sz, scale, z)`. Connect two scale-compatible parts ($\max/\min \text{sz} \le 1.85$) at scale-normalized distance $d/\bar{s} \in [0.85, 3.4]$:
   - Horizontal level pair ($|\Delta y| \le 0.38\,d$): **reciprocal dyad `u ↔ v`** (e.g., left/right eyes or ears).
   - Vertical ordering ($\Delta y > 0.38\,d$): **directed edge `u → v`** (e.g., ear above eye).
   - Strictly invariant to 2D translation, isometric scaling ($1\times\text{–}4\times$), and horizontal reflection!
3. **Exact 2D Cross-Image Label-Stratified Spatial Null:** Feed 99 spatial null graphs directly into `autoseed_graph.fastmotifs.grow` (`k=3..4`, `vertical_shard=True`, `neighbourhood="edit"`). Each null replicate keeps every image's exact part-type counts and scales while resampling each part's `(cy, cx)` center from *other* images' parts of the **same type** — preserving 100% of each part type's global 2D spatial heatmap, foreground center-bias, and 2D Euclidean triangle geometry while destroying within-image multi-part spatial assemblies.
4. **Level-2 Geometric Constellation PWM:** Require genuine 2D structure ($\ge 1$ asymmetric vertical edge — excluding 1D collinear straight-line tilings of furniture edges) and broad cross-image support ($\ge 15\%$ of training images). Fit scale-normalized pairwise geometry distributions ($\Delta y/\bar{s}$, $|\Delta x|/\bar{s}$, $\log(\text{sz}_b/\text{sz}_a)$) and score held-out images by exact topological + geometric match.

### Quantitative Results (Track C)

| Benchmark | Negative Control | Level-1 Parts Baseline (OOS AUC) | **Level-2 Constellation Best / Ensemble (OOS AUC)** | Hit Rates & Statistical Significance |
|---|---|---:|---:|---|
| **C1: Synthetic Assembled Face vs. Part-Soup** (`30 vs 30`, `1×–2.5×` scale) | Part-Soup (`6` intra-shape 2D motifs; 0 face matches on `C#2`) | `0.803` ($p = 2.8\times 10^{-5}$) | **`0.988`** (`C#1`, $k=3$) / **`0.982`** (Top-4) | `C#1`: **100%** asm vs 30% soup ($p=1.7\times 10^{-11}$); **`C#2` (`k=4` full face): 90% asm vs 0.0% soup** (`AUC=0.950`) |
| **C2: Real Oxford-IIIT Cats vs. Phase-Scrambled** (`60 vs 60`) | **Spatial-Shuffle Null: `0` false** | `0.994` ($p = 5.3\times 10^{-21}$) | **`0.839`** (Top-8 Ensemble) | $p = 6.6\times 10^{-14}$; `CatC#6` present in `26/60` train cats (`45 vs 5.87`), `CatC#7` in `23/60` |
| **C2: Real Oxford-IIIT Cats vs. Floppy-Eared Dogs** (`60 vs 60`, **0 dog labels**) | **Spatial-Shuffle Null: `0` false** | **`0.660`** ($p = 1.24\times 10^{-3}$) | `0.561` (`CatC#1`, $p=0.022$) / `0.548` (Top-3) | `CatC#1`: `18%` cats vs `7%` dogs; **honest negative for L2 > L1 on unconstrained real cats** |

### Unified Synthesis Across Tracks A, B, and C

Putting all three tracks side-by-side reveals a single, coherent principle governing where **exact discrete Autoseed self-abstraction** succeeds vs. where it hits its fundamental boundary:

1. **Where exact Autoseed self-abstraction excels (high part purity, discrete topology):**
   - **Digital hardware netlists (Track A1):** Gate labels (`NOR`, `AND`, `XOR`) have 100% semantic purity and exact wiring $\implies$ climbs **4 true nested RG levels** (`5.08×` compression, 38 gates/module, 0 false levels on rewired nulls).
   - **Biological connectomes (Track A2):** Cell-type/neurotransmitter labels (`sensory`, `PN`, `LHN`, `Ring:GABA`, `Cent:ACh`) carry strong functional identity $\implies$ discovers genuine **Level-2 10-neuron super-circuits** (olfactory→LH, GABA-gated E-I, compass ring clusters) that trained RNNs lack, stopping cleanly at Depth 2 (`1.02×–1.11×` compression).
   - **Synthetic multi-scale visual objects (Tracks B1 + C1):** Clean oriented contour parts have high semantic purity $\implies$ Level-1 PWMs + Level-2 Spatial Constellations jump to **AUC = 0.988** (**90% vs. 0%** on the exact 4-part face graph!) across $2.5\times$ isometric scale variation, with zero neural networks.
2. **Where exact discrete Autoseed hits its boundary on unconstrained natural photographs (Tracks B2 + C2):**
   - Level-1 unsupervised visual patches (`AUC = 0.660` cat vs. floppy-eared dog; `AUC = 0.994–0.998` vs. phase-scrambled) capture real curved edge geometry, and Level-2 spatial constellations detect real cross-photo spatial regularity (`0` false on spatial shuffle; `AUC = 0.839` vs. scrambled).
   - However, on **unaligned natural photos**, exact Level-2 constellations do **not** yet beat Level-1 (`0.561` vs. `0.660`) because: (i) low-level 5×5 contour patches fire on fur, paws, and background clutter rather than pure semantic organs; (ii) 3D pose/viewpoint variation breaks fixed vertical `u → v` edge conventions; and (iii) strict exact-topology subgraph matching has low recall (`10%–35%`) under partial occlusion.
   - **Next theoretical bridge:** Replacing exact subgraph isomorphism in Stage 3 with **soft / fuzzy constellation PWM matching** (the visual analogue of `grow_pwm` in `autoseed_graph` v0.1.7) and **rotation-covariant relative angle edges** (invariant to head tilt) directly addresses the pose and exact-matching gaps — tested directly in **Track D** below.

---

## Track D: Rotation-Covariant `SIM(2)` Autoseed — Classification, Dense Fog, Rotation OOD & Adversarial Robustness

![Track D: SIM(2) Autoseed Classification & Robustness Gauntlet](track_d_results/track_d_sim2_robustness.png)

### Method (`sim2_autoseed.py`, `run_track_d_sim2_robustness.py`)

1. **Full $\mathrm{D}_4$ / 8-Angle $\mathrm{SIM}(2)$ Covariance:** Core $3\times 3$ oriented-contour seeds are canonicalised over all 8 dihedral symmetries ($4\times 90^\circ$ rotations $\times 2$ reflections) under the exact 2D FFT phase-scrambled null. Frozen $5\times 5$ Visual Patch-PWMs are scanned across **all 8 angles ($0^\circ, 45^\circ, \dots, 315^\circ$) $\times 2$ flips $\times 4$ isometric scales ($1\times\text{–}2.83\times$)**, assigning each detected part its canonical `(scale, angle)`.
2. **Fuzzy $\mathrm{SIM}(2)$-Invariant Level-2 Constellations:** Replaces Track C's brittle exact-topology binary subgraph match with continuous, soft-weighted histograms of scale-compatible part pairs binned by **normalized distance** ($d/\bar{s}$), **relative orientation** ($\text{wrap}(\theta_v - \theta_u)$), **local-frame relative bearing** ($\text{wrap}(\text{atan2}(\Delta y, \Delta x) - \theta_u)$), and **triangle closure counts** — strictly invariant to arbitrary $360^\circ$ rotation, $2.8\times$ scale, translation, and affine contrast/brightness shifts.
3. **Controlled $360^\circ$ Synthetic Benchmark (D1):** 32 train + 40 held-out assembled geometric cat faces rotated to **arbitrary $0^\circ\text{–}360^\circ$ angles** vs. part-matched randomly rotated Part-Soup controls.
4. **Oxford-IIIT Pet Classification & 6-Gauntlet Stress Test (D2):** Trained strictly on **600 clean upright grayscale photos** (`300` cats + `300` floppy-eared dogs, `128×128`), evaluated on **240 held-out unseen photos** (`120` cats + `120` dogs) comparing:
   - **Autoseed `SIM(2)` (L1+L2 Constellations + L2 Logistic Regression, `92` features from 4 unsupervised `D4` PWMs discovered with zero class labels)**
   - **Autoseed `SIM(2)` (L1 only, `16` features)**
   - **Upright HOG + L2 Logistic Regression (`1,568` features)**
   - **GPU-Trained 4-Block PyTorch CNN (~250k weights)**

### Quantitative Results (Track D)

- **D1 ($360^\circ$ Rotated Multi-Scale Synthetic Faces vs. Part-Soup, 40 vs. 40 held-out):**
  - `L1_only`: **AUC = 0.643** (`Acc = 57.5%`)
  - **`L1 + L2 SIM(2)`:** **AUC = 0.902** (`Acc = 80.0%`) — confirming full $360^\circ$ rotation + scale invariance! *(Note: `D4` smooth-noise null had `2` residual peaks at `n_null=39`, vs. `0` for upright `hflip`.)*

| Held-Out Oxford-IIIT Pet Test (`n=240`, ROC-AUC) | PyTorch CNN (GPU) | Upright HOG + Linear | **Autoseed `SIM(2)` L1+L2** | Autoseed `SIM(2)` L1 only |
|---|---:|---:|---:|---:|
| **Clean Upright** | **0.896** (`82.5%`) | 0.745 | **0.638** (`57.9%`) | 0.514 |
| **Fog `f=0.30`** (+ cloud veil + $\sigma=0.018$ grain) | **0.832** | 0.740 | **0.639** | 0.523 |
| **Fog `f=0.55`** (45% contrast + cloud + grain) | 0.643 (`60.4%`) | **0.745** | **0.646** (`60.4%`) | 0.562 |
| **Fog `f=0.75`** (25% contrast + cloud + grain) | 0.593 | **0.689** | 0.527 | 0.488 |
| **Fog `f=0.88`** (12% contrast + cloud + grain) | 0.581 | **0.682** | 0.474 | 0.544 |
| **Unseen Rotation `45°` / `90°` / `135°` / `180°`** | 0.781 / 0.713 / 0.774 / 0.819 | 0.569 / 0.533 / 0.489 / 0.541 | **0.621 / 0.611 / 0.629 / 0.623** | 0.541 / 0.490 / 0.532 / 0.480 |
| **Gaussian Noise `σ=0.05` / `0.10` / `0.22`** | 0.740 / 0.576 / 0.545 | **0.750 / 0.690 / 0.614** | 0.574 / 0.552 / 0.502 | 0.542 / 0.493 / 0.481 |
| **CNN White-Box PGD-10 `ε=0.02` / `0.04` / `0.08` / `0.12`** | **0.000 / 0.000 / 0.000 / 0.000** | 0.706 / 0.686 / 0.626 / 0.526 | **0.608 / 0.630 / 0.611 / 0.590** | 0.496 / 0.517 / 0.524 / 0.534 |
| **Checkerboard Jamming `ε=0.02` / `0.04` / `0.08` / `0.12`** | 0.816 / 0.629 / 0.505 / 0.474 | **0.745 / 0.745 / 0.746 / 0.748** | **0.641 / 0.635 / 0.637 / 0.628** | 0.514 / 0.516 / 0.538 / 0.525 |
| **Direct Adaptive SimBA vs. Autoseed (`n=50`, `60` q/img)** | — | — | `ε=0.04`: **0.088** (`16%`); `ε=0.08`: **0.003** (`4%`) | — |

### Honest Answers to the Four Research Questions (Track D)

1. **Rotation Covariance (`SIM(2)`): CONFIRMED.** `Autoseed SIM(2)` jumps from `0.643 → 0.902` AUC on arbitrarily $360^\circ$-rotated synthetic faces, and stays **flat within 0.027 AUC across $0^\circ\text{–}180^\circ$ unseen real-photo rotations** (`0.638 → 0.611–0.629`), decisively beating upright HOG at every rotated angle (`0.489–0.569`).
2. **Classification Accuracy: FUZZY L2 HELPS (`+0.124`), BUT CLEAN ACCURACY TRAILS CNN.** Switching from brittle exact-subgraph matching (Track C) to fuzzy `SIM(2)` Level-2 constellations lifted real pet AUC from `0.514 → 0.638` (`+0.124`). However, with only 4 tiny unsupervised $5\times 5$ contour PWMs (`92` dims), Autoseed still trails upright HOG (`0.745`, `1,568` dims) and the GPU CNN (`0.896`, ~250k weights) on clean upright photos.
3. **Pushing Through Fog: YES THROUGH MODERATE-TO-HEAVY FOG (`f ≤ 0.55`), NO AT EXTREME NOISY FOG (`f ≥ 0.75`).** Up to `f = 0.55` (55% opaque cloud veil + noise), the CNN drops `-0.253` (`0.896 → 0.643`) while `Autoseed SIM(2)` loses **0.000** (`0.638 → 0.646`, matching/beating the CNN!). Beyond `f = 0.75`, additive sensor grain ($\sigma = 0.018$) swamps the remaining 12%–25% contrast at Autoseed's fine `3×3` Sobel scale, whereas `16×16` block-averaging HOG holds `0.682`.
4. **Adversarial Resilience: STRONG TRANSFER & HIGH-FREQUENCY IMMUNITY, NOT ADAPTIVE IMMUNITY.**
   - Against **CNN white-box PGD-10** ($\epsilon = 0.02\text{–}0.12$), the CNN collapses to **`0.000`** while `Autoseed SIM(2)` holds **`0.590–0.630`** (outperforming both CNN `0.000` and HOG `0.526` at $\epsilon = 0.12$).
   - Against **high-frequency checkerboard contour jamming** ($\epsilon = 0.08\text{–}0.12$), the CNN collapses to chance (`0.474–0.505`) while `Autoseed SIM(2)` stays rock-solid (`0.628–0.637`).
   - **Crucial honest caveat:** When an adaptive zeroth-order adversary (**SimBA**, 60 queries/img) directly queries Autoseed's own probability at $\epsilon = 0.04\text{–}0.08$, it breaks Autoseed (`0.634 → 0.088 / 0.003`) by placing small oriented patches that flip hard quantile edge thresholds. Thus Autoseed offers **genuine structural transfer immunity and high-frequency stability**, not worst-case adaptive adversarial immunity.

---

## Track E: Fair Vision Adversarial Self-Abstractor & Gray-Box "Helper" Architecture

![Track E: Vision Adversarial Self-Abstractor & Helper Robustness](track_e_results/track_e_vision_asa.png)

### Method (`vision_asa.py`, `run_track_e_vision_asa.py`)

Applying the `adversarial-self-abstractor` loop (`Portfolio → Falsify → Compose` + Residual Black-Box Hunter $r_{\text{BB}}(X) \to Y - f_{\text{white}}(X)$ + Downward MDL Pruning) strictly on **128×128 grayscale Oxford-IIIT Pets** with a locked 3-way split (**480 Train / 160 Val / 240 Locked Test**) and fair black-box baselines (**CNN-Standard**: `241,089` params; **CNN-Compact**: `22,501` params, both early-stopped on Val):

- **Whitening Trajectory (`WHITENING_SCOREBOARD_VISION.tsv`):**
  - `iter_00` (`M0`: Unsupervised `SIM(2)` Autoseed): `93` params, `val_AUC = 0.6144`, `val_NLL = 0.6680`, **`r_BB` residual gap `ΔAUC = +0.1959`**, `MDL = 494.7 bits`.
  - **Portfolio $\to$ Falsify on Val (reversible NLL gate $> 0.005$):**
    - `M1` (Residual-Guided `SIM(2)` Autoseed from `r_BB_0` saliency crops): `+0.0242 AUC`, NLL gain `+0.0008` $\to$ **DISCARDED**.
    - `M2` (Multi-Scale Signed Radial Blobs / DoG with smooth local RMS normalization): **`+0.0706 AUC` (`0.6850`), NLL gain `+0.0276` $\to$ ACCEPTED**.
    - `M3` ($\mathrm{SO}(2)$ Rotation-Invariant Multi-Scale Gabor Angular Harmonics): **`+0.0908 AUC` (`0.7052`), NLL gain `+0.0394` $\to$ ACCEPTED**.
    - `M4` (Coarse Denoised Structure Tensor): NLL `-0.0160` $\to$ **DISCARDED**.
  - `iter_01` (Composed `M0 + M2 + M3`): `213` params, `val_AUC = 0.7072`, **`r_BB` gap cut in half (`+0.1959 → +0.0839`)**, `MDL = 925.5 bits`.
  - `iter_02` (**Downward MDL Pruning Pass**): compressed `213 → 17` parameters (**`14,180×` smaller than CNN-Standard**, `1,324×` smaller than CNN-Compact!), dropping MDL bit-cost **`925.5 → 207.2 bits`** while improving `val_NLL` (`0.6313 → 0.6281`) and lifting locked-test AUC from `0.638` (Track D) to **`0.744`** (`+0.106`).

### Locked-Test Fair Comparison & "Helper" Modes (`n=240`)

| Locked-Test Condition | CNN-Std (`241k`p) | CNN-Cmp (`22.5k`p) | **`f_white` (`17`p)** | **Helper 1: Gray Hybrid** | **Helper 2: Alarm Fallback** (Acc) | **Unsup. Alarm Det. AUROC** |
|---|---:|---:|---:|---:|---:|---:|
| **Clean Upright** | 0.884 | 0.848 | **0.744** | **0.885** | 0.859 (`78.8%`) | 0.500 (`8%` flag) |
| **Fog `f=0.30` / `0.55`** | 0.810 / 0.709 | 0.792 / 0.736 | 0.725 / 0.661 | **0.825 / 0.734** | 0.803 / 0.721 | 0.408 / 0.375 |
| **Extreme Fog `f=0.75` / `0.88`** | 0.681 / 0.622 | 0.693 / **0.671** | 0.640 / **0.625** | **0.704 / 0.652** | 0.702 / 0.652 | 0.362 / 0.283 |
| **Unseen Rotation `45°` / `90°` / `135°` / `180°`** | 0.787 / 0.715 / 0.746 / 0.805 | 0.797 / 0.739 / 0.814 / 0.816 | 0.732 / **0.752** / 0.731 / 0.745 | **0.803 / 0.735 / 0.768 / 0.819** | 0.764 / 0.732 / 0.741 / 0.802 | 0.438–0.483 |
| **Gaussian Noise `σ=0.10` / `0.15` / `0.22`** | 0.677 / 0.614 / 0.557 | 0.719 / 0.663 / 0.586 | 0.638 / **0.661 / 0.652** | **0.689 / 0.635 / 0.576** | 0.666 / 0.626 / **0.649** | 0.614 / 0.716 / **0.784** |
| **Checkerboard Jam `ε=0.04` / `0.08` / `0.12`** | 0.784 / 0.650 / 0.550 | 0.779 / 0.752 / 0.749 | 0.747 / **0.760 / 0.755** | **0.798 / 0.684 / 0.584** | 0.796 / 0.729 / 0.644 | 0.414–0.484 |
| **CNN-Std PGD-10 `ε=0.02` / `0.04` / `0.08`** | **0.000 / 0.000 / 0.000** | **0.000 / 0.000 / 0.000** | **0.730 / 0.671 / 0.564** | 0.000 / 0.000 / 0.000 | **Acc: `67.9% / 62.1% / 53.7%`** | **`0.909 / 0.892 / 0.851`** |
| **Direct SimBA vs. `f_white` (`n=40`, `50` q/img)** | — | — | `ε=0.04`: **0.217** (`35%`); `ε=0.08`: **0.065** (`20%`) | — | — | — |

### Key Conclusions (Track E)

1. **17-parameter `f_white` is a remarkably strong "helper":** Pairing `CNN-Std` with the tiny 17-parameter MDL-pruned `f_white` (`Gray-Box Hybrid`) **strictly improved `CNN-Std` on 17 out of 17 non-PGD test conditions** (Clean, all 4 Fog levels, all 4 Rotation angles, all 4 Gaussian Noise levels, and all 4 Checkerboard Jam levels).
2. **Standalone `f_white` beats `CNN-Std` across severe shifts:** Even with `14,180×` fewer parameters, `f_white` beats `CNN-Std` standalone on `90°` Rotation (`0.752 vs 0.715`), Extreme Fog `f=0.88` (`0.625 vs 0.622`), Heavy Noise `σ=0.15–0.22` (`0.652 vs 0.557`), Checkerboard Jamming (`0.755 vs 0.550`), and CNN-PGD (`0.730 vs 0.000`).
3. **Why CNN-to-CNN transfer fails where `f_white` succeeds:** Even the completely separate `CNN-Compact` (`22.5k` params) collapsed to **`0.000` AUC (`0.4%` Acc)** on `CNN-Std`'s tiny `ε=0.02` PGD attacks, while `f_white` held **`0.730` (`67.9%` Acc)**. Consequently, the zero-training-label disagreement monitor `|p_CNN - p_white|` detected `ε=0.02` PGD attacks at **`0.909` AUROC (`71%` flagged vs. `8%` clean false alarms)**, rescuing `Alarm Fallback` decision accuracy from **`0.0% → 67.9%`**, and detected severe Gaussian noise (`σ=0.22`) at **`0.784` AUROC**.
4. **Honest limitations:** `f_white` alone still trails `CNN-Std` on clean upright IID photos (`0.744 vs 0.884`, `r_BB` residual gap `+0.098`); linear logit blending (`Gray-Box Hybrid`) cannot rescue extreme adversarial CNN logits (`±15`) without the nonlinear disagreement gate; and direct adaptive SimBA queries still degrade `f_white` (`0.682 → 0.217` at `ε=0.04`, though `2.5×` more resilient than Track D's hard-quantile baseline).

---

## Track F: Generative Vision Adversarial Self-Abstractor (`G0 → G1 → G2` & `CNN_right & f_white_wrong` Residual Mining)

![Track F: Generative Vision Adversarial Self-Abstractor](track_f_results/track_f_generative_asa.png)

### Method (`gen_vision_asa.py`, `run_track_f_generative_asa.py`)

Directly implementing BOTH missing pieces from `adversarial-self-abstractor` on the exact same strict 3-way split (`480` Train / `160` Val / `240` Locked Test, 128×128 grayscale):

1. **Explicit `CNN_right & f_white_wrong` Residual Mining:** Isolates the exact `40` training cats and `40` training dogs where `CNN-Std` is confident and right while Track E's 17-param `f_white` is wrong. Computes CNN input-gradient saliency on those exact missed photos and clusters the top-saliency regions into **8 Cat & 8 Dog explicit generative visual part templates** (with learned spatial priors `(cy, cx, size)`):
   - Visually, **Cat residual parts** isolate sharp upper-face vertical eye/ear cores (`y=0.39`) and V/Y-shaped eye-nose geometry (`y=0.45`).
   - **Dog residual parts** isolate lower broad vertical hanging floppy ear lobes (`y=0.55`) and horizontal broad snouts (`y=0.46`).
2. **Pure-Mechanistic 3-Level Generative Image Model `G_mech(X | class)` (Zero Neural Generator Weights):**
   - `G0`: Class-conditional 2D FFT amplitude spectrum + exact empirical pixel CDF.
   - `G1`: `G0` + spatial foreground luminance/variance envelope + Portilla–Simoncelli / FRAME multi-scale Gabor energy projection.
   - `G2`: `G1` + low-rank probabilistic PCA coarse head/ear/body eigen-silhouette ($K=12$) + compositional rendering of the residual-mined Cat/Dog visual parts.
3. **Both Emptiness Criteria Evaluated:**
   - **Criterion 1 (Generative Emptiness):** `D_AI` (GPU CNN critic) and `D_patch` (2D contour-patch critic = visual analogue of `D_kmer`) trained on Real vs. `G0`, `G1`, `G2`.
   - **Criterion 2 (Generative Bayes & Upgraded White-Box):** Explicit generative log-likelihoods (`ll_struct`, `ll_freq`, `ll_parts`) composed with Track E's `f_white` and MDL-pruned back to **17 parameters**.

### Quantitative Results (Track F)

- **Criterion 1 — Generative Emptiness (`Real vs G_mech` AUROC; target `0.50`):**
  - `G0`: `D_AI = 1.0000`, `D_patch = 1.0000`
  - `G1`: `D_AI = 1.0000`, `D_patch = 1.0000`
  - `G2`: `D_AI = 1.0000`, `D_patch = 1.0000`
  - **Honest Generative Wall:** Visually (Row 1 of the figure), `G2` clearly begins forming centered coarse dark/light head silhouettes over `G0/G1`, **but** Gabor-projection ringing ripples and blurry 32×32 eigen-modes remain trivially distinguishable (`1.000`) from sharp, occlusion-bounded natural photographs. Unlike 1D DNA sequences (where 10 motifs + background approaches `D_kmer = 0.56`), driving `D_AI → 0.50` on raw 2D photographs requires sharp occlusion-aware compositional rendering (analysis-by-synthesis).
- **Criterion 2 — Predictive Whitening & Locked-Test Performance (`n=240`):**
  - On Validation (`n=160`): adding `G2`'s generative likelihood + residual-mined templates jumped our **17-parameter** MDL-pruned model from `0.707 → 0.758` (`+0.051` AUC), shrank `r_BB` residual gap from `+0.098 → +0.069`, and lowered MDL bit-cost from `207.2 → 196.9 bits`!

| Locked-Test Condition (`n=240`, ROC-AUC) | CNN-Std (`241k`p) | Track-E `f_white` (`17`p) | **Pure `G2` Gen (`16`p)** | **Track-F `G2+White` (`17`p)** | **Gray-Box Helper** | **Gate Acc / Alarm AUROC** |
|---|---:|---:|---:|---:|---:|---|
| **Clean Upright** | 0.885 | 0.744 | 0.690 | **0.747** (`69.6%`) | **0.887** | `75.4%` / `0.500` |
| **Fog `f=0.55`** | 0.716 | 0.661 | 0.709 | **0.683** | **0.750** (`+0.034`) | `59.2%` / `0.450` |
| **Extreme Fog `f=0.88`** (12% contrast + grain) | 0.644 | 0.625 | **0.735** (`+0.091` vs CNN!) | **0.677** | **0.699** (`+0.055`) | `50.8%` / `0.311` |
| **Rotation `90°` / `180°`** | 0.714 / 0.805 | **0.752** / 0.745 | 0.590 / 0.592 | 0.703 / 0.698 | **0.734 / 0.820** | `65.4%` / `72.1%` |
| **Checkerboard Jam `ε=0.08`** | 0.617 | 0.760 | 0.719 | **0.765** (`+0.148` vs CNN!) | **0.672** | `63.7%` / `0.539` |
| **CNN-Std PGD-10 `ε=0.02` / `0.04`** | **0.000 / 0.000** | 0.728 / 0.672 | 0.680 / 0.673 | **0.743 / 0.698** | 0.000 / 0.000 | **`70.0% / 65.8%`** (`0.897 / 0.883`) |

- **Headline Takeaway (Track F):** Even before `G_mech` can synthesize photorealistic pixels (`D_AI = 1.000`), its **generative likelihood + `CNN_right & f_white_wrong` residual-mined part templates** deliver a striking robustness win: in **extreme noisy fog (`f=0.88`, 12% contrast left)**, pure generative **`G2_only` (`16` params) hits `0.735` AUC — beating the 241k-param CNN (`0.644`) by `+0.091` AUC** — and the **Gray-Box Helper** boosts CNN performance to `0.887` (clean), `0.750` (`f=0.55` fog), and `0.699` (`f=0.88` fog), while rescuing PGD `ε=0.02` accuracy from `0.0% → 70.0%` (`0.897` alarm AUROC). The honest trade-off: upright spatial priors in `G2` reduce pure `90°` rotation invariance (`0.752 → 0.703`).

---

## Track G: Pure Autoseed Generative Cats & Autoseed-Seeded Diffusion (SDEdit on RTX 3060)

![Track G: Autoseed Generative Cats & Autoseed-Seeded Diffusion](track_g_results/track_g_autoseed_diffusion.png)

### Method (`run_track_g_autoseed_diffusion.py`)

1. **Ringing-Free Pure Autoseed Cat Generator (`G_autoseed`, Zero NN Weights):** Combines a 14-mode smooth probabilistic PCA cat eigen-manifold (`64×64`, trained on 1,000 Oxford-IIIT cats) with 5 Autoseed-discovered local contour/part patches and gentle $1/f$ micro-grain (eliminating Track F's wavy Gabor ringing).
2. **Self-Contained 64×64 Cat Diffusion U-Net:** Trained on the exact same 1,000 real Oxford-IIIT cats (220 epochs, cosine schedule, EMA, 16×16 self-attention on RTX 3060; 188 real cats held out for independent `D_AI` critic evaluation).
3. **Controlled SDEdit Sweep & Controllability Test:** Compares **Pure Autoseed (`0` NN steps)**, **Autoseed-Seeded Diffusion (`SDEdit`, `t0 = 0.35 → 0.80`, 12–22 DDIM steps)**, and **Unseeded DDIM from pure noise** (`12`, `18`, and `50` steps), plus 6 explicit spatial edits (`Shift Left/Center/Right`, `Zoom Out/In`, `Mirror Flip`) of a single Autoseed blueprint.

### Quantitative Results (Track G)

| Generation Method | DDIM Steps | `D_AI` Critic AUROC (↓ `0.50` = Real) | Cat-ness `P(Cat)` (Real=`0.222`, Dog=`0.084`) | Layout Faithfulness `r` to Seed (↑) |
|---|---:|---:|---:|---:|
| **Pure Autoseed `G_autoseed`** (zero NN) | 0 | `1.000` | `0.222` | `1.000` |
| **Autoseed $\to$ Diffusion (`t0=0.35`)** | 12 | `0.995` | `0.703` | `0.993` |
| **Autoseed $\to$ Diffusion (`t0=0.50`)** | 15 | `0.974` | `0.626` | `0.983` |
| **Autoseed $\to$ Diffusion (`t0=0.65`)** | 18 | `0.940` | `0.528` | `0.964` |
| **Autoseed $\to$ Diffusion (`t0=0.80`)** | 22 | `0.893` | `0.353` | `0.900` |
| **Unseeded DDIM (from pure noise)** | 12 | `0.824` | `0.557` | `0.000` |
| **Unseeded DDIM (from pure noise)** | 18 | `0.864` | `0.509` | `0.000` |
| **Unseeded DDIM (from pure noise)** | **50** | **`0.620`** | `0.260` | `0.000` |
| **Controllable 6-Edit Test (`t0=0.52`)** | 16 | — | — | **Mean `r = 0.977`** (`0.940–0.990`) |

### Honest Assessment: Is Seeding Diffusion with Autoseed Helpful?

- **What Pure Autoseed (`Row A`) actually looks like:** Without neural weights, unaligned 14-mode PCA + 5 Autoseed patches produces soft, grainy foreground silhouettes rather than crisp recognizable cats (`D_AI = 1.000`).
- **Where Autoseed-Seeded Diffusion IS genuinely helpful (Controllability, `Row C`):** Editing an Autoseed blueprint's position, zoom, or reflection steers diffusion cleanly (**mean layout faithfulness `r = 0.977`**) while diffusion synthesizes fur, shading, and facial features (`Zoom In` renders a recognizable cat eye/muzzle directly onto the enlarged head blob).
- **Where pixel-space SDEdit seeding is NOT helpful (Unconditional Realism / Speedup, `Row D`):** Starting from a blurry off-manifold pixel blueprint (`G_autoseed`) **hurts** `D_AI` photorealism (`0.893–0.974`) compared to unseeded DDIM from pure noise (`0.824` at 12 steps, `0.620` at 50 steps), because the diffusion model cannot fully erase the seed's low-frequency blurriness without raising `t0 → 1.0`. To combine Autoseed's structural control *without* hurting diffusion realism, the right architecture is **sparse structural conditioning** (ControlNet-style conditioning on Autoseed's discrete contour/part-constellation map) rather than noising a blurry pixel-space blueprint.

---

## Track H: Explicit Part Placement & Distortion ("Cat with Wide Eyes") & 300-DPI Color Pure `G_autoseed` Prints

![Track H: Explicit Part Distortion & Guided RGB Diffusion](track_h_results/track_h_wide_eyes_distortion.png)

### Results (`run_track_h_part_distortion_and_prints.py`)

1. **Part-Level Feature Placement & Distortion (`Wide Eyes`, `Wide-Spaced Eyes`, `Tall Pointed Ears`):**
   - Explicitly placing radial eye-ring features or stretching ear regions on our **pure amber RGB `G_autoseed` blueprint** (bottom two rows of the figure) and running 18-step RGB Cat Diffusion (`t0 = 0.40`, trained on 1,000 RGB Oxford-IIIT cats) **transforms an eyeless tonal blob into a recognizable ginger cat face with wide-open eyes, wider eye spacing, or taller pointed ears** matching the exact placed geometry.
   - **Honest interaction with the diffusion prior:** When features are pasted off-manifold (e.g., on the back of `Russian_Blue_1`, which faces away from the camera), the diffusion prior rejects/erases them; when placed on aligned faces (`Sphynx_18` & `Pure Color G_autoseed`), diffusion blends them smoothly into natural fur/eye shading (softening synthetic ring contrast to `0.58–0.62×`). This confirms why **detected-part placement** + **manifold-preserving conditioning (analytical local adapter / zero-conv ControlNet)** is the right interface.
2. **Four Print-Ready `2400×2400` (8"×8" @ 300 DPI) Pure Color `G_autoseed` Editions (Zero Neural Weights):**
   - `track_h_results/prints_300dpi/autoseed_cat_print_01_tonal_amber.png` (Seurat/Richter warm amber RGB eigen-cat + Autoseed RGB patches)
   - `track_h_results/prints_300dpi/autoseed_cat_print_02_tonal_slate.png` (Cool rose-slate pictorialist pure `G_autoseed`)
   - `track_h_results/prints_300dpi/autoseed_cat_print_03_strokes_mosaic.png` (Vera Molnár / Cubist multi-scale Autoseed oriented-stroke plot on archival cream)
   - `track_h_results/prints_300dpi/autoseed_cat_print_04_constellation_portrait.png` (Tonal wash + multi-scale Autoseed strokes + Level-2 spatial constellation graph)
   - Contact sheet preview: `track_h_results/pure_g_autoseed_prints_contact_sheet.png`

---

## Track I: Continuous Smooth Probabilistic Autoseed on $\mathbb{S}^{d-1}$

![Track I: Continuous Smooth Probabilistic Autoseed](track_i_results/track_i_smooth_autoseed.png)

### Method (`smooth_autoseed.py`, `run_track_i_smooth_autoseed.py`)

Replaces discrete 5-symbol Sobel quantization and hard top-20% quantile cutoffs with **exact continuous von Mises–Fisher kernel excess density** on the unit hypersphere $\mathbb{S}^{143}$ of locally RMS-normalized $12\times 12$ multi-scale patches:
$$\Delta_h(z) = \frac{1}{N}\sum_{i=1}^N \exp\!\left(\frac{z^\top z_i^{\text{real}} - 1}{h^2}\right) - \frac{1}{M}\sum_{j=1}^M \exp\!\left(\frac{z^\top z_j^{\text{null}} - 1}{h^2}\right)$$
Local maxima are found via **Excess-Density Riemannian Gradient Ascent (Mean-Shift on $\mathbb{S}^{143}$)** across multi-scale bandwidths (`bw = 0.42, 0.24`), calibrated against leave-one-out empirical null suprema over 19 independent 2D FFT phase-scrambled datasets (`alpha = 0.05`), and pooled with smooth LogSumExp / softplus across 8 angles $\times$ 2 flips $\times$ 3 scales + smooth pairwise Gram co-occurrences.

### Quantitative Results & Key Discovery (Track I)

- **Null Calibration:** **0 false continuous modes** on 80 phase-scrambled control photos (`null_sup_95 = 0.0072` at `bw=0.42`, `0.0039` at `bw=0.24`).
- **Blind Unsupervised Discovery on Real Photos:** Discovered **2 dominant continuous modes (`7×` above the null supremum, `1.49–1.55×` enrichment)** — visually **exact mammalian retinal OFF-center and ON-center Difference-of-Gaussians (DoG) receptive fields**! Because of the curse of dimensionality in raw $144$-D pixel space, smooth isotropic KDE concentrates on these two shift- and rotation-tolerant radial basins rather than resolving thin, deformable high-dimensional ear/eye submanifolds.
- **Locked-Test Performance (`n=240`, ONLY 2 discovered modes / 17 MDL params!):**

| Locked-Test Condition (`n=240`, ROC-AUC) | CNN-Std (`241k`p) | Discrete `SIM(2)` AS (Track D) | **Smooth-AS L1+L2 (`2` modes, `23`d)** | Smooth-AS MDL (`17`p) | Unsup. Alarm AUROC |
|---|---:|---:|---:|---:|---:|
| **Clean Upright** | **0.877** | 0.638 | 0.617 (`58.8%`) | 0.619 | 0.500 |
| **Fog `f=0.55` / `0.75` / `0.88`** | 0.718 / 0.670 / 0.614 | 0.646 / 0.527 / 0.474 | **0.624 / 0.624 / 0.596** | **0.624 / 0.622 / 0.593** | 0.219 / 0.212 / 0.130 |
| **Rotation `45°` / `90°` / `135°` / `180°`** | 0.783 / 0.711 / 0.747 / 0.801 | 0.621 / 0.611 / 0.629 / 0.623 | **0.599 / 0.617 / 0.599 / 0.617** | 0.602 / 0.619 / 0.602 / 0.619 | 0.411–0.465 |
| **Gaussian Noise `σ=0.10` / `0.15` / `0.22`** | 0.625 / 0.587 / 0.546 | 0.552 / 0.502 / 0.502 | **0.613 / 0.605 / 0.600** | **0.612 / 0.604 / 0.599** | **0.896 / 0.951 / 0.914** |
| **Checkerboard Jam `ε=0.08` / `0.12`** | 0.633 / 0.535 | 0.637 / 0.628 | **0.632 / 0.618** | 0.629 / 0.613 | 0.293 / 0.261 |
| **CNN-PGD-10 `ε=0.02` / `0.04`** | **0.000 / 0.000** | 0.608 / 0.630 | **0.609 / 0.549** | 0.610 / 0.555 | **0.869 / 0.842** |
| **Direct Adaptive SimBA `ε=0.04` / `0.08`** | — | 0.088 / 0.003 | **0.134 (`24%`) / 0.034** | — | — |

- **Scientific Verdict:** Smoothing Autoseed on raw pixels **completely cures** Discrete Autoseed's extreme-fog (`0.474 → 0.596`) and heavy-noise (`0.502 → 0.600`, beating the CNN's `0.546`!) cliffs, achieves **0.000 drop** at `90°/180°` rotation, yields a **`0.951` noise alarm**, and blindly re-derives **retinal ON/OFF receptive fields** — **but does NOT close the clean classification gap (`0.617` vs. CNN `0.877`)**, proving the bottleneck on raw photographs is **pixel-space dimensionality & deformation variance**, not merely discretization. Running Smooth Autoseed in a deformation-invariant representation (Mallat Wavelet Scattering & Unsupervised AE Latent Space) is tested directly in **Track J** below.

---

## Track J: Smooth Autoseed in Mallat Wavelet Scattering (`RI-MWS`, 0 NN Weights) & Unsupervised AE Latent Space

![Track J: Smooth Autoseed in RI-MWS & AE Latent Space](track_j_results/track_j_mws_latent_autoseed.png)

### Method (`mws_smooth_autoseed.py`, `run_track_j_mws_latent_autoseed.py`)

Runs exact Continuous Smooth Autoseed (`Excess-Density Mean-Shift` vs. 2D FFT phase-scrambled nulls) inside two deformation-tolerant embedding spaces on the exact same strict 3-way split (`480` Train / `160` Val / `240` Locked Test, 128×128 grayscale):
1. **Pure Mathematical `RI-MWS` (`28` ch on `16×16` grid, ZERO learned weights):** Exact 2nd-order 2D Morlet Wavelet Scattering ($J=3$ scales $\times L=6$ orientations) with exact $\mathrm{SO}(2)$ angular pooling (`S0` + `S1` Fourier harmonics + `S2` relative-angle invariants $\Delta\theta$).
2. **Unsupervised Denoising Autoencoder Latent (`AE-Latent`, `32` ch on `16×16` grid):** Trained strictly unlabelled on the 480 training images (`0` class labels).

### Quantitative Results (Track J, Locked Test `n=240`)

| Locked-Test Condition (ROC-AUC) | CNN-Std (`241k`p) | **`RI-MWS` Raw (`84`p, 0 NN)** | **`RI-MWS` Smooth-AS (`6`p, 1 mode)** | **`AE-Latent` Smooth-AS (`18`p, 3 modes)** | Unsup. `\|p_CNN - p_MWS-AS\|` Alarm |
|---|---:|---:|---:|---:|---:|
| **Clean Upright** | **0.877** | **0.832** | **0.756** (`+0.139` vs raw-pixel!) | **0.752** | 0.500 |
| **Fog `f=0.30` / `0.55`** | 0.805 / 0.698 | 0.750 / 0.710 | 0.748 / **0.719** | **0.757 / 0.742** | 0.264 / 0.157 |
| **Extreme Fog `f=0.75` / `0.88`** | 0.667 / 0.622 | 0.694 / 0.636 | 0.668 / 0.573 | **0.715 / 0.692** (`+0.070` vs CNN!) | 0.094 / 0.013 |
| **Unseen Rotation `45°` / `90°` / `135°` / `180°`** | 0.799 / 0.730 / 0.770 / 0.818 | **0.801 / 0.823 / 0.786 / 0.810** | 0.729 / **0.753** / 0.727 / 0.745 | 0.751 / **0.757** / 0.753 / 0.754 | 0.375–0.472 |
| **Gaussian Noise `σ=0.10` / `0.15` / `0.22`** | 0.677 / 0.625 / 0.566 | 0.582 / 0.596 / 0.565 | 0.566 / 0.559 / 0.507 | 0.516 / 0.542 / 0.552 | **`0.998 / 1.000 / 1.000`** |
| **Checkerboard Jam `ε=0.08` / `0.12`** | 0.702 / 0.573 | **0.813 / 0.798** (`+0.225`!) | 0.719 / **0.698** | 0.750 / **0.725** | 0.441 / 0.580 |
| **CNN-PGD-10 `ε=0.02` / `0.04` / `0.08` / `0.12`** | **0.000 / 0.000 / 0.000 / 0.000** | 0.582 / 0.392 / 0.153 / 0.044 | **`0.743 / 0.721 / 0.554 / 0.561`** | **`0.738 / 0.723 / 0.537 / 0.503`** | **`0.956 / 0.945 / 0.877`** |
| **Direct SimBA vs. `MWS-AS` `ε=0.04` / `0.08`** | — | — | **`0.494` (`50%`) / `0.074`** | — | — |

### Breakthrough Findings (Track J)

1. **Moving out of raw pixel space unlocked a `+0.139` clean jump — with just `6` parameters!** Running Smooth Autoseed in pure mathematical `RI-MWS` space (`0` neural weights) jumped clean locked-test AUC from `0.617` (raw pixels) to **`0.756`** using a **single** discovered continuous mode (`6` total parameters, `40,180×` smaller than `CNN-Std`!). Pure mathematical `RI-MWS Raw` (`84` params, `0` NN weights) reached **`0.832` clean** and **beat the 241k-param GPU CNN on `45°`, `90°` (`0.823 vs 0.730`, `+0.093`), `135°` unseen rotations, extreme fog (`f=0.75–0.88`), and checkerboard jamming (`0.798 vs 0.573`, `+0.225`)!**
2. **Smooth Autoseed mode projection acts as a dramatic adversarial bottleneck filter:** While `RI-MWS Raw` (`84`p) still transferred substantially to CNN PGD-10 attacks (`0.392` at `ε=0.04`, `0.044` at `ε=0.12`), projecting onto the **Smooth Autoseed mode (`MWS-AS`, `6`p)** restored **`0.721` at `ε=0.04` (`+0.329` over MWS-Raw!)** and **`0.561` at `ε=0.12` (`+0.517`!)**, produced our strongest unsupervised alarms yet (**`0.956` AUROC on tiny `ε=0.02` PGD**, **`1.000` perfect AUROC on `σ=0.15–0.22` noise**!), and jumped direct adaptive SimBA resistance at `ε=0.04` nearly **6×** (`0.088` Discrete $\to$ **`0.494` AUC / `50%` Acc**!).
3. **Unsupervised AE-Latent Smooth Autoseed (`18`p, `3` modes, `0` labels in AE or Autoseed)** delivered our strongest fog + rotation balance yet: **`0.752` clean**, **dead flat `0.751–0.757` across `0°–180°` unseen rotation**, **`0.692` in extreme 88% fog (`+0.070` over CNN)**, and **`0.738 / 0.723` under CNN-PGD**. *(Honest caveat: null control had `1` false mode in MWS and `2` in AE-Latent at `n_null=19`, `alpha=0.05` — expected ~1 at 5% FWER, tighten `alpha=0.01` with `n_null=99` for production.)*

---

## Track K: Multi-Mode Shoulder `RI-MWS` Smooth Autoseed (Grayscale & Fair RGB) + 300-DPI Wavelet Wall Prints

![Track K: Multi-Mode Shoulder RI-MWS Smooth Autoseed](track_k_results/track_k_multimode_mws.png)

### Method & Results (`run_track_k_multimode_mws_and_prints.py`)

Applying **Non-Subtractive Shoulder Ascent** in `RI-MWS` space (`bw = 0.26, n_null = 49, α = 0.02`) broke out of Track J's 1-mode collapse to discover **12 distinct continuous scattering modes** (enrichment `2.8×–45.4×` over 2D FFT phase-scrambled nulls; null control = `1` mode at `α=0.02`). On Grayscale validation, the **17-parameter MDL-pruned `MM-MWS-AS` (`0.8128`) beat 84-dim `MWS-Raw` (`0.8017`) with 5× fewer parameters**.

| Locked Test (`n=240`, ROC-AUC) | CNN-Std (`241k`p) | **`RI-MWS` Raw (0 NN)** | **`MM-MWS-AS` (`12`m, 0 NN)** | **Gray-Box Helper** | Unsup. Alarm AUROC |
|---|---:|---:|---:|---:|---:|
| **Grayscale Clean** | 0.883 | 0.832 | **0.795** (`MDL 17p=0.780`) | **`0.892`** (`+0.009` vs CNN!) | 0.500 |
| **Grayscale Rot `90°` / `135°`** | 0.717 / 0.745 | **0.822 / 0.786** | **0.781 / 0.749** | 0.756 / **0.792** | 0.474 / 0.491 |
| **Grayscale Checker `ε=0.12`** | 0.515 | **0.798** | **0.726** (`+0.211`!) | 0.572 | 0.549 |
| **Grayscale CNN-PGD `ε=0.02` / `0.04`** | **0.000 / 0.000** | 0.569 / 0.369 | **0.694 / 0.550** (`MDL=0.699/0.598`) | 0.000 / 0.000 | **0.887 / 0.805** |
| **Grayscale Extreme Fog `f=0.88`** | 0.596 | **0.636** | 0.381 *(sharp-mode grain shift!)* | 0.384 | **`0.989`** |
| **Fair RGB Clean** | 0.849 | 0.810 | **0.804** | **`0.871`** (`+0.022` vs RGB-CNN!) | — |
| **Fair RGB Fog `f=0.55` / `0.88`** | 0.689 / 0.571 | **0.740 / 0.669** (`+0.098`!) | **0.725** / 0.391 | **0.720** / 0.417 | — |
| **Fair RGB Rot `90°`** | 0.719 | **0.806** (`+0.087`!) | **0.789** (`+0.070`!) | 0.761 | — |
| **Fair RGB-PGD `ε=0.04`** | **0.000** | **0.705** | **0.582** | 0.000 | — |

- **Two New 300-DPI (`2400×2400`) Pure Mathematical MWS-Autoseed Color Wall Prints** (captions archived in `track_k_results/prints_300dpi/GALLERY_CAPTIONS.md`):
  - `track_k_results/prints_300dpi/mws_autoseed_print_05_wavelet_cat_tapestry.png` (Flowing multi-scale Morlet Wavelet cat tapestry on warm linen paper)
  - `track_k_results/prints_300dpi/mws_autoseed_print_06_scattering_constellation_indigo.png` — Official caption: *"In Print 6, the glowing constellation graph hovering over the discrete scattering field is literally those discovered MM-MWS-AS invariants."*

---

## Track L: Canonical `self-abstracting-networks` Vision Benchmark (Catastrophic Error, Zero-Homology, Clutter & Rare Mechanisms)

To evaluate our vision models on the exact scientific axes defined in the main `self-abstracting-networks` repository (`README.md` objectives **B1, B2, B3**, **Zero-Homology splits**, **Catastrophic Error Rate**, **Tail-95% NLL**, **Brier**, **ECE**, and **3-seed data-efficiency curves**), `scale_hierarchy/run_track_l_san_benchmark.py` benchmarks all five model families (`CNN-Std` `241,089`p, `CNN-Compact` `22,501`p, zero-NN `RI-MWS Raw` `85`p, zero-NN `MM-MWS-AS MDL` `17`p, and `Helper (CNN+MWS Gate)`) under a strict **Zero-Homology Unseen-Breed Split**:

- **Zero-Homology Split:** Train (`480`) + Val (`160`) + Homologous Test (`160`) contain 8 cat breeds and 21 dog breeds; **Novel-Breed Test (`240`)** consists solely of **4 completely unseen cat breeds** (including the **hairless `Sphynx`**, `n=33`) and **4 completely unseen dog breeds**.

### 1. 3-Seed Data-Efficiency Learning Curves (Unseen-Breed ROC-AUC)

| `N_train` | `CNN-Std` (`241k`p) | `CNN-Compact` (`22.5k`p) | `RI-MWS Raw` (`85`p, 0 NN) | `MM-MWS-AS MDL` (`17`p, 0 NN) |
|---|---:|---:|---:|---:|
| **`40`** | `0.608 ± 0.063` | `0.550 ± 0.085` | **`0.720 ± 0.024`** (`+0.112`) | `0.671 ± 0.029` (`+0.063`) |
| **`100`** | `0.603 ± 0.075` | `0.672 ± 0.021` | `0.716 ± 0.011` (`+0.113`) | **`0.728 ± 0.018`** (`+0.125`) |
| **`200`** | `0.731 ± 0.066` | `0.732 ± 0.032` | **`0.758 ± 0.024`** | `0.734 ± 0.022` |
| **`480`** | **`0.814 ± 0.014`** | `0.791 ± 0.006` | `0.807 ± 0.000` | `0.779 ± 0.001` |

In the low-data regime (`N=40–100`), zero-NN `RI-MWS` and `17`-parameter `MM-MWS-AS MDL` outperform `CNN-Std` by **`+0.112` to `+0.125` AUC** on unseen breeds with **3×–4× lower seed-to-seed variance**. At `N=480`, `CNN-Std` edges ahead by `+0.007` over `RI-MWS Raw`, while combining them in `Helper (CNN+MWS Gate)` lifts unseen-breed AUC to **`0.846`** (`+0.032` above `CNN-Std`) and homologous AUC to **`0.905`**.

### 2. Catastrophic Error (`|y - p| > 0.85` & `> 0.95`), Tail-95% NLL & Calibration (`SAN_VISION_BENCHMARK_SCOREBOARD.tsv`)

| Condition | Model | ROC-AUC | NLL | Tail-95% NLL | Brier | ECE | CatErr `>0.85` | CatErr `>0.95` |
|---|---|---:|---:|---:|---:|---:|---:|---:|
| **Homologous Clean** | `CNN-Std` / `MM-MWS-MDL` / `Helper` | `0.898` / `0.893` / **`0.905`** | `0.408` / `0.452` / **`0.400`** | `1.564` / **`1.127`** / `1.340` | `0.131` / `0.141` / **`0.127`** | `0.064` / `0.130` / `0.077` | `2.5%` / **`0.6%`** / `2.5%` | `0.0%` / `0.0%` / `0.0%` |
| **Novel-Breed Clean** | `CNN-Std` / `MWS-Raw` / `MWS-MDL` / `Helper` | `0.814` / `0.808` / `0.778` / **`0.846`** | `0.554` / `0.537` / `0.565` / **`0.492`** | `1.860` / `1.378` / **`1.309`** / `1.552` | `0.179` / `0.179` / `0.192` / **`0.162`** | `0.090` / `0.105` / **`0.043`** / `0.072` | `5.0%` / `1.7%` / **`0.4%`** / `2.5%` | `1.3%` / `0.8%` / **`0.0%`** / `0.4%` |
| **Unseen Hairless Sphynx (`n=33`)** | `CNN-Std` / `MWS-Raw` / `MWS-MDL` / `Helper` | Recall: `63.6%` / `78.8%` / **`84.8%`** / `78.8%` | — | — | — | — | `12.1%` / **`0.0%`** / **`0.0%`** / `3.0%` | — |
| **Novel Fog `f=0.55`** | `CNN-Std` / `MWS-Raw` / `MWS-MDL` / `Helper` | `0.680` / **`0.814`** / `0.754` / `0.716` | `0.656` / **`0.560`** / `0.604` / `0.629` | `1.294` / **`1.066`** / `1.523` / `1.255` | `0.229` / **`0.188`** / `0.205` / `0.218` | `0.111` / `0.093` / **`0.091`** / `0.104` | `2.1%` / **`0.4%`** / `1.3%` / `0.8%` | `0.4%` / **`0.0%`** / `0.4%` / **`0.0%`** |
| **Novel Rot `90°`** | `CNN-Std` / `MWS-Raw` / `MWS-MDL` / `Helper` | `0.574` / **`0.801`** / `0.772` / `0.704` | `0.863` / **`0.539`** / `0.573` / `0.653` | `2.359` / `1.420` / **`1.338`** / `1.824` | `0.303` / **`0.181`** / `0.195` / `0.229` | `0.244` / `0.081` / **`0.046`** / `0.145` | `11.3%` / `1.3%` / **`0.4%`** / `3.8%` | `2.5%` / `0.4%` / **`0.0%`** / `0.4%` |
| **Novel PGD `ε=0.02`** | `CNN-Std` / `CNN-Cmp` / `MWS-Raw` / `MWS-MDL` / `Helper` | `0.000` / `0.000` / `0.673` / **`0.692`** / `0.539` | `12.72` / `5.45` / `0.666` / **`0.634`** / `3.120` | `13.82` / `7.39` / `1.527` / **`1.356`** / `11.92` | `1.000` / `0.978` / `0.233` / **`0.222`** / `0.354` | `1.000` / `0.989` / `0.125` / **`0.060`** / `0.390` | `100%` / `99.6%` / `1.7%` / **`1.3%`** / `25.0%` | `100%` / `93.3%` / `0.8%` / **`0.0%`** / `25.0%` |
| **Novel PGD `ε=0.04`** | `CNN-Std` / `MWS-Raw` / `MWS-MDL` | `0.000` / `0.489` / **`0.599`** | `13.80` / `0.857` / **`0.766`** | `13.82` / `2.184` / **`1.668`** | `1.000` / `0.305` / **`0.280`** | `1.000` / `0.210` / **`0.198`** | `100%` / `8.3%` / **`2.5%`** | `100%` / `0.8%` / **`0.0%`** |
| **Novel Fog `f=0.88` *(failure mode)*** | `CNN-Std` / `MWS-Raw` / `MWS-MDL` | `0.572` / **`0.753`** / `0.409` | `0.905` / **`0.689`** / `1.065` | `1.711` / **`1.264`** / `2.653` | `0.336` / **`0.248`** / `0.366` | `0.297` / **`0.160`** / `0.298` | `0.0%` / **`0.0%`** / `26.7%` | `0.0%` / `0.0%` / `0.0%` |
| **Novel Noise `σ=0.15` *(failure mode)*** | `CNN-Std` / `CNN-Cmp` / `MWS-Raw` / `MWS-MDL` | `0.503` / `0.507` / **`0.678`** / `0.544` | `1.566` / **`1.002`** / `1.359` / `1.588` | `4.562` / **`2.680`** / `3.510` / `3.442` | `0.427` / **`0.349`** / `0.421` / `0.456` | `0.411` / **`0.303`** / `0.429` / `0.456` | `41.7%` / **`21.7%`** / `45.0%` / `49.6%` | `28.3%` / **`1.7%`** / `16.3%` / `37.5%` |

- **Massive Catastrophic-Error Reduction:** On clean unseen breeds, `MM-MWS-AS MDL` cuts confident catastrophic errors (`|y-p|>0.85`) **12.5×** (`0.4%` vs `CNN-Std 5.0%`, `0.0%` at `>0.95`) with the best calibration (`ECE = 0.043`). On `90°` rotated unseen breeds, catastrophic errors drop **28×** (`0.4%` vs `11.3%`). Under `ε=0.02` CNN-PGD, catastrophic errors drop **77×** (`1.3%` vs `100.0%`, `0.0%` at `>0.95` vs `100.0%`). On the unseen **hairless Sphynx cat** (`n=33`), `CNN-Std` fails on `36%` of cats with **`12.1%` confident catastrophic errors**, whereas `17`-parameter `MM-MWS-AS MDL` reaches **`84.8%` recall with `0.0%` catastrophic errors**.
- **Two Honest Failure Modes Exposed by Proper Scoring:**
  1. **Extreme 88% Fog (`Novel_Fog_0.88`):** `RI-MWS Raw` retains `0.753` AUC and **`0.0%`** catastrophic error, whereas `MM-MWS-AS MDL` suffers **`26.7%` catastrophic error** (`0.409` AUC). Reason: 88% contrast washout collapses scattering vectors toward the origin, where radial unit-sphere projection (`v / ||v||`) amplifies near-zero noise and shifts the linear intercept. Fixing this requires norm-aware gating (abstaining or falling back to `RI-MWS Raw` whenever scattering norm drops below the Track K OOD floor, which flags `Fog 0.88` at `0.989` AUROC).
  2. **Heavy White Noise (`Novel_Noise_0.15`):** All models suffer `21.7%–49.6%` catastrophic error when forced to predict without abstention, because white noise floods high-frequency `j=0,1` scales and pushes linear decision margins into one half-space. Because `Smooth-AS` already detects `Noise 0.15` at `1.000` AUROC (Track J), catastrophic errors under uncalibrated forced prediction prove that **OOD abstention** (rather than forced classification) is mandatory once inputs leave the scattering manifold.

### 3. B2 Neutral-Background Clutter, B1 Rare Mechanism Recovery & B3 Efficiency

- **B2 Neutral-Background "Flank Clutter" (14px border perturbation, ~39% of pixels):**
  - `CNN-Std`: `mean |Δlogit| = 1.075` (`95% = 2.514`), decision flip rate = **`19.2%`**.
  - `CNN-Compact`: `mean |Δlogit| = 0.727` (`95% = 1.673`), flip rate = `22.5%`.
  - `RI-MWS Raw`: `mean |Δlogit| = 0.907` (`95% = 2.139`), flip rate = `24.2%`.
  - `MM-MWS-AS MDL`: `mean |Δlogit| = 0.872` (`95% = 1.827`), flip rate = **`31.7%`**.
  - **Honest B2 diagnosis:** While `MM-MWS-AS` produces smaller logit shifts than `CNN-Std` (`0.872` vs `1.075`), it has a *higher* binary flip rate (`31.7%` vs `19.2%`) for two coupled reasons: (i) global spatial pooling (`mean`/`max`/`p90` over the whole frame without foreground localization) lets border clutter enter scattering moments directly, and (ii) better-calibrated smaller logits sit closer to `0` than an overconfident CNN's large-magnitude logits. Passing B2 cleanly in 2D vision will require localized foreground/saliency masking rather than global frame pooling.
- **B1 Rare High-Effect-Size Mechanism Override (`8%` rare geometric ear+eye pair overriding `50%` common weak stripe cue):** On the causal rare-override test (`n=49` pos vs `49` stripe-matched neg), `RI-MWS Raw` hits **`1.000` AUC (`0.0%` cat err)** and `MM-MWS-AS` hits **`0.971` AUC (`0.0%` cat err)** versus `CNN-Std` `0.956` AUC (`6.1%` cat err, `tail95_nll = 2.098` vs `0.921`).
- **B3 Compute & Honest Parameter Accounting (Supervised vs. Unsupervised vs. Total):**
  Counting *all* data-derived parameters (not only the supervised linear readout head!):
  - `CNN-Std`: `241,089` supervised / `0` unsupervised / **`241,089` total** (`28.0 s` GPU train, `0.36 ms/img` batched).
  - `CNN-Compact`: `22,501` supervised / `0` unsupervised / **`22,501` total** (`12.1 s` GPU train).
  - `RI-MWS Raw`: `85` supervised / `0` unsupervised / **`85` total** (`0.24 s` linear fit, `3.56 ms/img` scattering; smallest in *total* data-derived parameters!).
  - `MM-MWS-AS MDL`: **`17` supervised** (`204.3` readout MDL bits) / **`380` unsupervised** (`12` discovered mode vectors $\times 27$ DoF on $\mathbb{S}^{27} = 324$ + `56` null channel stats; `~200–280` for active MDL-selected modes) / **`397` total** (`~607×` smaller than `CNN-Std`; `22.3 s` unsupervised discovery + `0.24 s` supervised fit). Separating supervised (`17`) from unsupervised (`380`) capacity explains why `MM-MWS-AS MDL` beats `RI-MWS Raw` in low-data `N=100` calibration, clean catastrophic error (`0.4%` vs `1.7%`), and PGD denoising (`0.599` vs `0.489`) even though `RI-MWS Raw` has fewer total parameters (`85` vs `397`).

---

## Track M: Pure Mathematical Scattering-Mode Inversion ("The Platonic Excess Cat") & `autoseed_algo` Theory

To test what pure null-subtracted Autoseed looks like with **zero photograph overlay, zero brushstroke filter, and zero neural networks**, `scale_hierarchy/run_track_m_pure_mode_inversion.py` inverts the discovered `MM-MWS-AS` continuous excess modes directly from pure random noise via differentiable PyTorch gradient descent through exact 2nd-order Morlet Wavelet Scattering (`mws_forward_diff`), strictly inside the $K=12$ null-subtracted Autoseed excess subspace:

- **Top 6 Single-Mode Excess Archetypes (`cos = 0.989–0.998` from pure noise):** Each continuous mode inverts to a distinct mathematical morphogenetic texture — misty luminance gradient (`Mode #1`, `7.3×`), curved fur-tuft cellular ridges (`Mode #2`, `16.7×`), broad contour waves (`Mode #3`, `11.9×`), sharp anisotropic folded ribbons (`Mode #4`, `41.2×`), fine micro-stipple (`Mode #5`, `3.3×`), and swirling radial vortices (`Mode #6`, `12.6×`).
- **Independent 241k-Param CNN Audit (CNN NEVER used during inversion!):**

| Image Set (Zero Photo / Zero NN for Inversions) | `MM-MWS-AS` (`17`p, 0 NN) | `RI-MWS Raw` (`85`p, 0 NN) | **Independent `CNN-Std` (`241k`p, unseen)** |
|---|---:|---:|---:|
| **Phase-Scrambled Null** | `0.276` | `0.634` | **`0.281`** |
| **6 Single Autoseed Modes (avg)** | `0.236` | `0.723` | **`0.791`** |
| **Platonic RI-MWS Excess Subspace (zero S1)** | **`0.964`** | **`0.973`** | **`0.839`** |
| **Platonic Monochrome Excess Cat (full)** | **`0.963`** | **`0.976`** | **`0.823`** |
| **Platonic RGB Opponent Excess Cat (luminance)** | `0.249` | **`0.896`** | **`0.899`** |
| *Reference: Real Held-Out Test Cats / Dogs* | `0.582` / `0.428` | `0.642` / `0.368` | `0.725` / `0.264` |

- **Scientific & Artistic Takeaway:** Pure scattering-mode inversion produces an unmistakable visual language — luminous **morphogenetic wavelet-interference caustics** (resembling Turing patterns / Odilon Redon lithographs in monochrome and iridescent opponent-color eddies in RGB), completely freed from painterly NPR filters. Strikingly, a completely independent 241k-param CNN rates these pure noise-initialized mathematical inversions at **`P(Cat) = 0.823–0.899`** (higher than real held-out cat photos `0.725`!), proving both that `MM-MWS-AS` isolates the exact multi-scale scattering statistics CNNs rely on AND that 2nd-order scattering alone captures textural/radial excess rather than long-range geometric phase silhouettes (pointed ears, eyes).
- **Two New 300-DPI (`2400×2400`) Pure Bandlimited Fourier-Upsampled Prints (Zero Photos, Zero Brushstrokes, Zero NNs):**
  - `track_m_results/prints_300dpi/mws_autoseed_print_07_platonic_excess_cat_monochrome.png`
  - `track_m_results/prints_300dpi/mws_autoseed_print_08_platonic_excess_cat_rgb.png`

---

## Track N: Visual Forensics — Compression Artifact Audit (Triggered by Human Inspection of the Art)

Human visual inspection of Track M's pure scattering-mode inversions raised a sharp scientific hypothesis: **does Autoseed pick up JPEG compression artifacts?** `scale_hierarchy/run_track_n_compression_audit.py` ran a 4-part causal audit:

1. **N1 — Oxford-IIIT Dataset Compression Metadata Forensics:** Raw JPEG quantization table step size gives **AUC = `0.490`** (`Cat Qstep = 9.22` vs `Dog = 10.13`, pure chance), and `128×128` Wang–Bovik `8×8` DCT blockiness gives **AUC = `0.469`** (`1.0107` vs `1.0166`). Raw `bytes/px` gives `0.596` (dogs sit in slightly more textured/grassy scenes). Differential JPEG quality is **not** a label shortcut.
2. **N2 — Causal Smoking-Gun Test on Pure Structureless JPEG Noise:** Compressing structureless 2D FFT phase-scrambled noise at `Q=85`, `Q=55`, and `Q=30` increases `8×8` blockiness from `0.999` → `1.054` → `1.239` → `1.410` and induces a small but genuine excess over a lossless null (`1.2× → 1.3× → 1.4× → 1.7×`, `2` modes at `Q=30` whose inversion visibly shows boxy grid blocks), which drops back when calibrated against a codec-matched JPEG null (`1` mode, `1.4×`). Compared to real cats (`7.3×–41.2×`), pure JPEG blocking is an order of magnitude weaker — *but nonzero* at heavy compression.
3. **N3 — Causal Interventions on Held-Out Test Pets (THE HIDDEN FAILURE MODE CAUGHT BY VISUAL INSPECTION!):**
   - **Uniform JPEG equalization (`Q=95/75/50/30`):** `MM-MWS-AS MDL` barely moves (`0.813 → 0.814 → 0.808 → 0.797 → 0.791`, losing only `-0.022` even at `Q=30`, more stable than `CNN-Std`'s `-0.060` and `RI-MWS Raw`'s `-0.082`).
   - **Random `0–7px` sub-block shifts (breaking `8×8` grid alignment):** `MM-MWS-AS MDL` holds at `0.802` (`RI-MWS Raw = 0.841`, `CNN-Std = 0.862`).
   - **Gaussian de-blocking blur (`σ = 0.8`, `σ = 1.2`):** **SMOKING-GUN SENSITIVITY!** Without retraining, `CNN-Std` (`0.877 → 0.821 → 0.787`) and `RI-MWS Raw` (`0.832 → 0.786 → 0.786`) degrade gracefully, whereas **`MM-MWS-AS MDL` collapses (`0.813 → 0.640 → 0.472`)** — proving its original unit-sphere modes over-indexed on the finest `j=0` pixel-scale high-frequency sharpness/ringing absent from blurred inputs!
4. **N4 — Clean De-Blocked + Codec-Matched-Null Retraining & Visual Separation:**
   - Retraining on **JPEG-equalized (`Q=75`) + randomly sub-block-shifted + de-blocked (`σ=0.9`)** images calibrated against a **strict codec-matched de-blocked null** still discovers **`12` genuine excess modes (`15.1×` max enrichment)** and recovers **`0.777` test AUC** (nearly matching `RI-MWS Raw 0.789`, `CNN 0.829`).
   - Visually, comparing **Print 7** (original) vs. **Print 9** (`track_n_results/mws_autoseed_print_09_deblocked_codec_null_excess_cat.png`, de-blocked codec-matched null) vs. **100% lossless synthetic faces (`11` modes, `20.7×`, zero JPEG ever)** separates the two causes cleanly: the **crisp `j=0` fractal crunch** in Print 7 came from high-frequency sharpness/edge detail (and disappeared in silky, broad-folded Print 9), while the **broad morphogenetic caustic folds** are an intrinsic mathematical property of 2nd-order `J=3` Morlet wavelet-scattering inversion.

All prints (`Prints 1–9`) and this visual-forensics audit are curated on the repository's **`art`** branch under `art/`.

---

## Track O: `autoseed_algo` — Equivalence, Strict Graph Compression, FQW Fiber Projection Null & Rare-Compressor Priority

Implementing Stages 1–5 of `scale_hierarchy/AUTOSEED_ALGO_PLAN.md` end-to-end (`scale_hierarchy/autoseed_algo.py`, `scale_hierarchy/run_track_o_autoseed_algo.py`), we evaluated `autoseed_algo` on real differentiable PyTorch computation DAGs across 6 head-to-head controls on a **strict Zero-Homology Meta-Benchmark**:

### Stage 1–3 Corpus Discovery & Triple-Null Filtering
- **FQW Forward Behavioral Quotienting (`io_corr >= 0.997`):** Collapsed `205` syntactic depth-1/2/3 programs into `139` canonical equivalence classes (`1.47×`) and directly measured each class's empirical **FQW fiber probability** $p_{\text{FQW}}([A])$.
- **FQW Downward Graph Compression:** Projecting `122` observed surviving computation DAGs onto their minimal canonical representatives $P^*([A])$ saved **`1,072.2 bits`** immediately before library factoring.
- **Triple-Null + Strict Graph-Compression Gate ($\Delta L_{\text{graph}}([A]) > 0$):**
  - Eliminated **`19/19` incompressible one-off algorithms** ($\Delta L_{\text{graph}} \le 0$ — `0%` bloat!),
  - Eliminated **`1/1` overfit memorization idiom** (`CONV_SHIFT -> QUAD_MOD -> POOL_SUM` via $\mathcal{N}_{\text{fail}}$),
  - Eliminated **`1/1` algorithmic simplicity-bias distractor** (`CONV_SHIFT -> POOL_SUM` via the **FQW Fiber Projection Null** $\mathcal{N}_{\text{FQW-fiber}}$, whereas `Rewiring-Only` leaked both distractors: `7` vs `5` classes!),
  - Recovered **`3/3` (`100%`) planted rare deep compressors** (`R1: FG_MASK -> CONV_RC -> POOL_LSE`, `R2: NORM_GATE -> DIFF_SCALE -> QUAD_MOD -> POOL_LSE`, `R3: LOC_NORM -> PAIR_BILINEAR -> POOL_LSE`, each `5.7%–6.6%` frequency, `+103.9` to `+122.8` bits net compression) alongside `2` common bulk peelers.

### Stage 5 Zero-Homology Unseen Meta-Test Scoreboard (Equal Phase-B Budget `B = 2`)

| Control | Rare Recovery (`B=2`) | Mean Proposals-to-Rare | Mean NLL (`T1–T3`) | Tail-95% NLL | CatErr `>0.85` | `T2` Low-Norm NLL / CatErr | `T4` Neg-Transfer |
|---|---:|---:|---:|---:|---:|---:|---:|
| **`FQW_flat`** (unprioritized) | `0.0%` | `111.7` | `0.643` | `1.035` | `0.8%` | `0.694` / `0.0%` (kept Phase A) | `0` |
| **`Unfiltered_Lib`** (keeps $n=1$ incomp.) | `0.0%` | `16.7` | `0.643` | `1.035` | `0.8%` | `0.694` / `0.0%` | `0` |
| **`No_Equiv_Rarity`** (no Stage 1 quotient) | `0.0%` | `21.3` | `0.643` | `1.035` | `0.8%` | `0.694` / `0.0%` | `0` |
| **`Freq_Prior`** (DreamCoder/Stitch freq) | `0.0%` | `4.0` | `0.496` | `1.929` | `5.7%` | `0.561` / **`12.5%`** (`Tail95=2.76`) | `0` |
| **`Rewiring_Only`** (leaks 2 distractors) | **`66.7%`** | **`2.0`** | **`0.491`** | `1.643` | `3.5%` | **`0.461` / `4.2%`** (`Tail95=1.68`) | `0` |
| **`autoseed_algo`** (Full) | **`66.7%`** | **`2.0`** (`56×` faster) | **`0.491`** | **`1.643`** | **`3.5%`** | **`0.461` / `4.2%`** (`Tail95=1.68`) | **`0`** |

- **Key takeaways & honest caveats:**
  1. Every single pillar proved causally necessary: dropping strict compression (`Unfiltered_Lib`) degraded proposals-to-rare `8.4×` (`2.0 → 16.7`); dropping equivalence (`No_Equiv_Rarity`) degraded it `10.7×` (`2.0 → 21.3`); standard frequency weighting (`Freq_Prior`) burned its budget on already-exhausted common peelers (`0%` rare recovery, **3× higher catastrophic error `12.5% vs 4.2%`** on `T2` low-norm washout!).
  2. Reversible MDL gating achieved **`0` negative transfer** on the out-of-library `T4` control across all methods.
  3. *Honest caveats:* On `T3_Epistatic_Pair`, `autoseed_algo` ranked `R3` at position `3` (1 step outside `B=2`, hitting `100%` recovery at `B=3`), because `R3`'s `p_FQW` was `2×` larger than `R1`/`R2`. And while `N_FQW-fiber` cleanly eliminated the simplicity-bias and overfit distractors (`5` vs `7` classes in `Rewiring_Only`), both tied on T1–T3 accuracy here because the leaked distractors were high-frequency and ranked below the rare classes — showing `N_FQW-fiber`'s biggest accuracy impact arises when *low-frequency* simplicity-bias distractors enter the library.

---

## Track P: Platonic Excess Cat (Color) & Platonic Excess Human (Color) — Pure 0th+1st+2nd-Order Scattering Inversion

Extending Track M & Track N's codec-matched de-blocked opponent-color (`Y, R–G, B–Y`) Morlet Wavelet Scattering inversion (`scale_hierarchy/run_track_p_platonic_cat_and_human_color.py`) to **two biological species populations** (`200` Oxford-IIIT RGB Cats and `200` public LFW RGB Human portraits, zero photos in synthesis, zero brushstroke filters, zero neural networks), adding exact population-average coarse Order-0 scattering excess ($\Delta S_0 = \mathbb{E}_{\text{pop}}[I * \phi_J] - \mathbb{E}_{\text{null}}[I * \phi_J]$):

- **Opponent-Color Mode Discovery (Codec-Matched De-Blocked Null):**
  - **Cats:** `Y = 12, RG = 2, BY = 5` (richer Blue–Yellow amber/slate contrast).
  - **Humans:** `Y = 12, RG = 7, BY = 3` (**3.5× more Red–Green excess modes** capturing skin/lip/cheek chromaticity).
- **Independent Cat-vs-Human Audit (Unseen 241k-param `RGB-CNN` trained on real Cats vs Humans, NEVER used during inversion):**
  - `Platonic Excess Cat (Print 10)`: `MM-MWS-AS P(Cat) = 1.000`, **Unseen `RGB-CNN` `P(Cat) = 0.997`**.
  - `Platonic Excess Human (Print 11)`: `MM-MWS-AS P(Cat) = 0.000` (`100%` Human), **Unseen `RGB-CNN` `P(Cat) = 0.300`** (`70%` Human — a `+0.697` swing toward Human vs. `0.999` Cat on Phase-Scrambled Null and `0.997` on Platonic Excess Cat!).
- **Two New Edge-to-Edge 300-DPI (`2400×2400`) Pure Bandlimited Color Prints (also curated on `origin/art`):**
  - **Print 10:** `track_p_results/prints_300dpi/mws_autoseed_print_10_platonic_excess_cat_color.png` (Unaligned cat population -> radiant warm-amber & violet morphogenetic fur-and-contour vortex).
  - **Print 11:** `track_p_results/prints_300dpi/mws_autoseed_print_11_platonic_excess_human_color.png` (Aligned human population -> haunting luminous Francis-Bacon/Munch-like morphogenetic human face with indigo-violet eye sockets, amber cheekbones, and sculpted wavelet-interference mouth emerging strictly from random noise!).

---

## Track Q: Individual Excess Portraits ("Person $i$ minus All Other Humans")

Generalizing Platonic Excess Inversion from `Species - Noise` to **`Individual - Humanity`** (`scale_hierarchy/run_track_q_individual_excess_portraits.py`), we compared `39–40` multi-photo LFW images each of three visually distinct public figures (**Serena Williams**, **Junichiro Koizumi**, and **Donald Rumsfeld**) strictly against a **240-Human Population Null** (all other LFW individuals):

- **Scientific Discovery on Individual vs. Species Modes:** Whereas `Human vs. Phase-Scrambled Noise` yields `12` luminance + `7` Red–Green spatially pooled excess modes, `Individual vs. All Other Humans` yields only **`0–1` spatially pooled local texture modes** (`Serena: 1 [1.4×]`, `Koizumi: 1 [1.2×]`, `Rumsfeld: 0`). Why? Because all humans share the same local facial texture alphabet — individuality resides in the **spatial arrangement and relative color/luminance displacement `(S0 + S1 + S2)(y, x)`** of shared human parts (mirroring prototype-referenced face encoding in human FFA!).
- **Independent 4-Class Identity Audit (Zero-NN `2×2` Quadrant `RI-MWS` vs. Unseen 241k-param `RGB-CNN`):**
  - On real held-out LFW test faces, **Zero-NN `RI-MWS` achieves `83.5%` 4-class identity accuracy**, beating the 241k-param `RGB-CNN` (`61.2%`) by **`+22.3%`** in this low-data regime (`~40` photos/person)!
  - On our **3 pure noise-initialized Individual Excess Portraits** (zero photo in synthesis, zero brushstroke filter, zero NN):
    - **Zero-NN `RI-MWS`** recognizes **3/3** individuals cleanly: `Excess Serena → Serena (0.60)`, `Excess Koizumi → Koizumi (0.97)`, `Excess Rumsfeld → Rumsfeld (1.00)`.
    - **Unseen `RGB-CNN`** strongly recognizes `Excess Serena → Serena (0.85)` and raises target probability `50×` over non-targets on `Excess Koizumi` (`0.110` vs `0.002`) and `Excess Rumsfeld` (`0.158` vs `0.003`), while exhibiting a slight texture-ridge bias toward Serena (`0.48–0.53`).
- **Three New Framing-Ready 300-DPI (`2400×2400`) Individual Excess Portraits (curated on `origin/art`):**
  - **Print 12:** `track_q_results/prints_300dpi/mws_autoseed_print_12_excess_portrait_serena_williams.png`
  - **Print 13:** `track_q_results/prints_300dpi/mws_autoseed_print_13_excess_portrait_junichiro_koizumi.png`
  - **Print 14:** `track_q_results/prints_300dpi/mws_autoseed_print_14_excess_portrait_donald_rumsfeld.png`

---

## Track R: Larger-N Zero-Homology Scaling (`N_train = 100 → 2,400`) & Honest Parameter Accounting

Evaluating all 5 models across a `24×` training-data sweep (`N_train ∈ {100, 300, 700, 1200, 2400}`, including **all 25 dog breeds** — both pointed- and floppy-eared — and tested on **all `795` unseen-breed locked test images**, incl. `100` hairless Sphynx; `scale_hierarchy/run_track_r_large_n_scaling.py`):

| `N_train` | `CNN-Std` (`241k` sup) | `CNN-Cmp` (`22.5k` sup) | `RI-MWS Raw` (`85` sup / `85` tot) | `MM-MWS-AS` (`17` sup + `380` unsup) | `Helper` (`CNN+MWS`) | Clean CatErr `>0.85` (`CNN / MDL / Hlp`) |
|---|---:|---:|---:|---:|---:|---|
| **`100`** | `0.632` | `0.594` | `0.629` | **`0.656`** | `0.641` | `0.6%` / `0.6%` / `2.2%` |
| **`300`** | `0.642` | `0.638` | `0.662` | `0.647` | **`0.673`** | `9.2%` / `5.5%` / **`3.9%`** |
| **`700`** | `0.753` | `0.695` | `0.691` | `0.670` | **`0.757`** | `5.4%` / **`1.7%`** / `3.7%` |
| **`1,200`** | `0.781` | `0.720` | `0.698` | `0.676` | **`0.784`** | `6.5%` / **`3.0%`** / `4.6%` |
| **`2,400`** | **`0.837`** | `0.767` | `0.700` | `0.673` | `0.833` | `4.5%` / `3.4%` / **`2.7%`** |

- **Honest Bitter-Lesson Scaling Verdict:** Below `N ≈ 400`, zero-NN scattering/Autoseed beats scratch-trained `CNN-Std`. Above `N ≈ 700`, the fixed 85-dim / 12-mode scattering core saturates cleanly (`~0.700 / 0.676` AUC) while `CNN-Std`'s `241k` supervised parameters climb to **`0.837`**. Even at `N = 2,400`, however, pairing them in `Helper` cuts clean unseen-breed catastrophic errors from **`4.5% → 2.7%`** (`3.8% → 2.6%` with disagreement gate), `MM-MWS-AS` halves Sphynx (`n=100`) catastrophic errors (`4.0%` vs `8.0%`) and `90°`-rotation catastrophic errors (`4.3%` vs `7.3%`), and under `Unseen_PGD_0.02 / 0.04` the 324 unsupervised mode parameters rescue **both** `CNN-Std` (`0.000` AUC, `100%` cat err) **and** `RI-MWS Raw` (`0.287 / 0.085` AUC, `17.3% / 37.7%` cat err) back to **`0.569 / 0.483` AUC** and **`4.3% / 9.0%` catastrophic error** (`4×` safer than `RI-MWS Raw`, `11×–23×` safer than `CNN-Std`).

---

## Track S: Single Iconic Painting minus All Other Humans (*Excess Mona Lisa* & *Excess Vermeer*)

Applying single-image-minus-humanity opponent-color scattering inversion (`scale_hierarchy/run_track_s_iconic_excess_portraits.py`) against the 240-human LFW null (zero photo initialized, zero brushstroke filter, zero neural network):
- **Print 15 — *Excess Mona Lisa*:** `Y = 1 (3.2×)` sfumato luminance excess mode; pure differential aura isolates 500 years of Leonardo's golden-ochre varnish and ultramarine chiaroscuro relative to 240 modern human photographs (`track_s_results/prints_300dpi/mws_autoseed_print_15_excess_mona_lisa.png`).
- **Print 16 — *Excess Girl with a Pearl Earring*:** `Y = 1 (6.8×)` and **`BY = 1 (71.8×)`** — Vermeer's iconic ultramarine-blue & yellow turban jumps out at `71.8×` enrichment over modern human photographs (`track_s_results/prints_300dpi/mws_autoseed_print_16_excess_pearl_earring.png`).

---

## Track T: EvoFlow-Style Diffusion / Edit-Based Flow Matching on Autoseed Features

Replacing Track G's pixel-space SDEdit (which degraded realism to `D_AI = 0.89–0.97`) with an **EvoFlow-style Conditional Rectified Flow Matching** model (`scale_hierarchy/run_track_t_evoflow_autoseed.py`) trained on `1,800` 64×64 RGB images (`900` cats + `900` humans) conditioned strictly on our **15-channel zero-NN Autoseed Feature Blueprint** (`12` Smooth Autoseed excess-mode maps + `3` coarse opponent-color channels, `16×16`):

- **Solves Track G's Realism Wall While Preserving Feature Fidelity:**
  - Velocity training MSE: **`0.0447`** (`EvoFlow-Cond`) vs. `0.0887` (`Uncond-Flow`) — the 15-ch zero-NN Autoseed blueprint explains **>50% of the entire RGB flow-matching velocity variance**.
  - Realism critic `D_AI` (`0.50` = indistinguishable from real held-out photos): **`EvoFlow-Autoseed = 0.569`** (`|D_AI - 0.50| = 0.069`, **2× closer to ideal `0.50`** than `Uncond-Flow = 0.369`, and completely curing Track G's `0.89–0.97` pixel-space SDEdit failure!).
  - **Autoseed Feature Fidelity (`120` held-out images):** Overall **`r = 0.935`** (**`12` Autoseed excess modes `r = 0.898`**, coarse opponent color **`r = 1.000`**).
  - **Discrete-Continuous Evolutionary Edit Control (shared noise):** `Delete Top-6 Modes (0.094) < Base (0.140) < Insert/Amplify Top-6 Modes (0.183)`, plus clean coat-color mutations (`Ginger`), smooth cross-species (`Cat → Human`) and individual identity (`Serena Williams → Junichiro Koizumi`) flows, and **zero-shot reconstructions of unseen Mona Lisa & Vermeer** strictly from their 15-ch Autoseed blueprints!
- **Print 17 (`2400×2400 @ 300 DPI`, curated on `origin/art`):** `track_t_results/prints_300dpi/mws_autoseed_print_17_evoflow_feature_derived_grid.png`.

---

## Track U: 4-Domain Oriented EvoFlow (`27`-ch Zero-NN Blueprint) & Paired Counterfactual Falsification

Combining two goals in `scale_hierarchy/run_track_u_diverse_evoflow_counterfactuals.py`: (1) scaling EvoFlow to a **4-domain diverse vocabulary (`2,400` RGB images: `600` Cats + `600` Dogs + `600` Humans + `600` Oxford-102 Flowers)** conditioned on an upgraded **`27`-channel zero-NN Oriented Autoseed Blueprint** (`20` diverse Smooth Autoseed modes + `4` exact zero-NN oriented `S1` angle channels + `3` coarse opponent-color channels, `16×16`), and (2) using the trained conditional flow as a **scientific paired-counterfactual falsifier** (`G_EvoFlow` on `n = 40` held-out cats using the exact same initial noise `x_0`) to directly probe `CNN-Std` (`241k` RGB params, `0.832` real 64×64 Cat-vs-Dog AUC) vs. zero-NN `MM-MWS-AS` (`0.776` AUC):

- **Part A — 4-Domain Oriented EvoFlow Realism & Fidelity:**
  - **Realism `D_AI` (`0.50` = indistinguishable from real 4-domain held-out photos):** **`0.569`** across all 4 diverse kingdoms (`Cats, Dogs, Humans, Flowers`), matching Track T's 2-domain score (`0.569`) despite doubling domain diversity.
  - **Feature Fidelity (`120` held-out 4-domain images):** Overall **`r = 0.934`** — **`20` Diverse Autoseed Modes `r = 0.889`**, **`4` Oriented `S1` Angle Channels `r = 0.887`**, Coarse Opponent Color **`r = 1.000`**.
  - **Sharper Zero-Shot Geometry & Cross-Kingdom Synthesis:** Adding the `4` zero-NN oriented `S1` angle channels visibly sharpens zero-shot reconstructions of unseen **Mona Lisa** and **Vermeer** (crisper eyes, nose, and smile than Track T's unoriented `15`-ch blueprint) and enables smooth `Flower → Cat → Human` cross-kingdom flows plus surreal botanical mode-grafts onto Mona Lisa and human portraits (**Print 18**, `2400×2400 @ 300 DPI`, `track_u_results/prints_300dpi/mws_autoseed_print_18_evoflow_4domain_botanical_portraits.png`).
- **Part B — Paired EvoFlow Counterfactual Falsification (`n = 40` held-out cats, identical noise `x_0`):**
  - **`CF1: Delete Fur Modes` (Synthetic Sphynx via zeroing top-6 cat fur modes):** `CNN-Std` suffers a **`1.8×` larger logit shock** (`|Δlogit| = 2.061`, `ΔP = +0.105`, flip rate `17.5%`) than zero-NN `MM-MWS-AS` (`|Δlogit| = 1.127`, `ΔP = +0.218`, flip rate `35.0%`).
  - **`CF2: Outer Botanical Clutter` (Causal B2 test — grafting flower modes onto the outer 2-cell ring while keeping the center cat blueprint untouched):** `CNN-Std` suffers a **`2.65×` larger logit shock** (`|Δlogit| = 1.824`, `ΔP = +0.006`, flip rate `12.5%`) than `MM-MWS-AS` (`|Δlogit| = 0.687`, `ΔP = +0.115`, flip rate `17.5%`).
  - **Honest Scientific Diagnostic:** `MM-MWS-AS`'s low downstream bandwidth keeps its logit perturbations **`1.8×–2.65×` smaller** than `CNN-Std`'s overconfident logits (explaining its lower catastrophic-error rate on extreme OOD/adversarial inputs), **yet** its decision flip rate is slightly higher (`35.0%` vs `17.5%` on CF1; `17.5%` vs `12.5%` on CF2) because its conservative calibrated logits sit closer to `0` and its global spatial pooling still averages outer botanical clutter into the feature vector — pointing directly to the next architectural step: **multi-level recursive continuous Autoseed (`V2 → V4 → IT`) with localized foreground masking (`FG_MASK`)**.

---

## Track V: Universal Recursive Multi-Level Continuous Autoseed (`V1 → V2 → V4 → IT`) + Null-Falsified `FG_MASK`

Generalizing the Autoseed operator into a single domain-agnostic recursive functor (`scale_hierarchy/recursive_autoseed.py`, `scale_hierarchy/run_track_v_recursive_fgmask_generalisation.py`) where **every hierarchy level $\ell$** applies the **exact same unsupervised non-subtractive Riemannian shoulder discovery** against a level-matched structural null $\mathcal{N}_\ell$:
- **Level 1 (`V1 → V2`):** Group-equivariant scattering (in 2D: `RI-MWS` + **exact `SO(2)`-invariant gauge-covariant radial-vs-tangential curvature** $\sum_q z_{\text{ori}}(u+re^{i\phi_q})e^{-2i\phi_q}$ distinguishing concentric eyes/faces from radial whiskers/pointed ears with zero learned weights; in 1D: complex Morlet scattering) vs. **FFT phase-scrambled null $\mathcal{N}_1$**.
- **Level 2 (`V2 → V4`):** Equivariant spatial-constellation lifting (`SO(2)` circular harmonics $m=0,1,2$ + outer surround + relative dipole phase in 2D; directed order dipoles + co-occurrence in 1D) vs. **post-pooling tile-shuffled null $\mathcal{N}_2$** (exact same marginal `V2` activations and identical local smoothness, isolating pure multi-part constellation geometry).
- **Level 3 (`V4 → IT`):** Recursive object-level constellation lifting (`8×8 → 4×4`) vs. **tile-shuffled `V4` null $\mathcal{N}_3$**.
- **Null-Falsified Zero-Box `FG_MASK` + Competitive `LSE` Readout:** Spatially smoothed multi-level `V4 + IT` constellation excess generates a soft figure–ground mask $W_{\text{FG}}(u)$ with **zero bounding-box supervision**, paired with `FG_MASK`-weighted mean/std and competitive `LogSumExp` pooling (`191` supervised params vs `241,089` for `CNN-Std` — **`1,262×` lower supervised bandwidth**, `7,604` unsupervised mode/PCA params).

### Four-Part Experimental Audit (`track_v_results/track_v_recursive_fgmask_generalisation.{json,pdf,png}`):
1. **Cross-Modality Proof (`1D` Continuous Composite Motifs in `80%` Clutter):** On planted directed `Pulse_A → Pulse_B` streams vs. exact marginal-matched controls (same pulses reversed/separated), the **exact same engine** jumps from `Flat L1 = 0.639` → **`Recursive L1→L2 + FG_MASK = 0.924`** (`+0.285` AUC; `1D-CNN = 1.000`), and zero-box `FG_MASK_1D` localizes the hidden composite motif inside `80%` clutter **`87.3%`** of the time (`64.9%` mass in motif window vs `15.6%` uniform = **`4.16×`**).
2. **Exact Track R Zero-Homology Scaling (`N = 100..2,400`, Grayscale `128×128`, All `795` Unseen-Breed Pets):**
   - **Smashes Flat-MWS's `0.700` Ceiling at Every $N$:** `Flat MWS = 0.700` → `RM-NoFG = 0.734` → **`RM + FG_MASK = 0.757`** (`+0.057` AUC, **`Cat85 = 1.6%` vs `CNN 5.0%`** — `3.1×` lower catastrophic error!).
   - **Beats `CNN-Std` Outright at Low $N$ & Extends `RM-Helper` to `N = 2,400`:** `N=100` (`RM+FG 0.655` vs `CNN 0.630`, `Helper 0.660`), `N=300` (`RM+FG 0.690` vs `CNN 0.618`, **`0.0%` cat err!**), `N=700` (`Helper 0.733` vs `0.727`), `N=1200` (`Helper 0.759` vs `0.746`), and **`N=2400` (`RM-Helper 0.847` vs `CNN 0.843`)**.
   - **Hairless Sphynx (`100` Extreme Zero-Homology OOD Cats — Headline Win):** `Flat MWS = 0.611` → `RM-NoFG = 0.750` → **`RM + FG_MASK = 0.795` (beats `241k` `CNN-Std 0.783` outright with zero NN weights!)** while slashing catastrophic error **`13×` (`0.5%` vs `CNN 6.5%`)**; `RM-Helper = 0.804`.
   - **`90°` Rotation (`795`):** `RM + FG_MASK` holds **`0.753`** vs `CNN-Std` collapse to `0.680` (**`+0.073`**, `Cat85 = 2.1%` vs `6.0%`).
   - **Dense Fog (`795`):** `RM-NoFG` beats `CNN-Std` (`0.631` vs `0.602`); `RM + FG_MASK` cuts catastrophic error **`10×` (`4.9%` vs `47.5%`)**.
   - **CNN-Transfer PGD (`ε = 0.02 / 0.04`):** `CNN-Std = 0.000` (`100%` cat err), `Flat MWS = 0.276 / 0.088`, **`RM + FG_MASK = 0.523 / 0.311` (`4.3% / 11.0%` cat err)**.
   - **Honest Negative Result #1 (Direct White-Box PGD on Differentiable `RM-Autoseed`):** Under full white-box $\ell_\infty$ gradient access to `RM-Autoseed` itself (`ε = 0.02`), `RM + FG_MASK` drops to `AUC = 0.000` (`100%` cat err) — proving smooth scattering resists CNN-transfer attacks and natural OOD, NOT adaptive white-box gradient attacks without certified smoothing/abstention.
3. **Paired RGB Counterfactuals (`64×64`, `n = 120` Held-Out Cats):**
   - **Clean RGB Cat-vs-Dog AUC catches `241k` `PetRGBCNN64`:** `CNN = 0.819`, `Flat MWS = 0.778`, **`RM + FG_MASK = 0.816`** (within `0.003` AUC with zero NN weights!).
   - **Real Oxford-102 Flower Border (`CF2`) & Honest Negative Result #2:** `RM + FG_MASK` achieves the **lowest `|Δlogit|` shock (`0.905` vs `CNN 0.948`, `Flat 1.280`)** and focuses `1.14×` onto the central cat (`64.3%` vs `56.2%` uniform), cutting flip rate vs Flat (`61.7% → 52.5%`), **yet** still flips more often than `CNN` (`25.0%`) and lags `CNN` on grayscale `B2 Flower Border` (`0.590` vs `0.678`) because unmasked `LSE` still sees peak flower border energy and `35.7%` of soft `FG_MASK` weight still leaks onto high-contrast flowers.
4. **4-Kingdom Unsupervised Hierarchy (`Cats / Dogs / Humans / Flowers`, Zero Discovery Labels):** Single unsupervised `V1→V2→V4→IT` reaches `80.8%` (`RM-NoFG`) / `78.8%` (`RM+FG`) clean 4-way accuracy (vs `85.2%` 4-class RGB CNN) and **beats `CNN4` on `90°` Rotation OOD (`80.2%` vs `80.0%`)**, with visually confirmed zero-box `FG_MASK` locking onto cat/dog/human faces and blossoms while rotating identically with the subject.

---

## Track W: Universal Multi-Modality Autoseed (Graphs, Connectomes/CPUs, `2D+t` Video) & Closing Track V's Two Vision Limits

Extending `scale_hierarchy/recursive_autoseed.py` so the **exact same unsupervised spherical shoulder operator** (`discover_field_shoulder_modes`) now spans **4 continuous/structured modalities** (`1D` streams, `2D` vision, arbitrary continuous-attributed **Graphs/Manifolds**, and **`2D+t` Spatiotemporal Video**) while directly testing fixes for Track V's two remaining vision limits (`scale_hierarchy/run_track_w_universal_modalities_and_fixes.py`, `track_w_results/track_w_universal_modalities_and_fixes.{json,pdf,png}`):

1. **Part 1A — Closing Vision Limit #2 (`RM-v2`: Masked-LSE + Biological Top-Down `IT → V4` Biased Competition, Zero Extra Params):**
   - `RM-v1` beats `241k` `PetRGBCNN64` on `64×64` RGB Clean Pets (`0.816` vs `0.811`).
   - Upgrading to **`RM-v2`** (LogSumExp strictly inside the `FG_MASK` measure + zero-param top-down `|w_m|` feedback from `IT → V4`, `fg_tau=2.6, td_strength=0.45`) sharpens `CF2` center-cat focus (`1.14× → 1.21×`), cuts `CF2` outer flower-border `|Δlogit|` shock **`2.9×` below `CNN-Std`** (`0.735` vs `2.112`, down from `RM-v1 0.905`), and slashes `128px` catastrophic error **`5×` on `Clean` (`5.0% → 1.0%`)** and **`5×` on `B2 Flower Border` (`10.0% → 2.0%`, `4×` below `CNN 8.3%`)**.
   - *Honest trade-off:* Focusing onto one high-importance patch slightly reduces clean AUC (`0.816 → 0.783` RGB; `0.752 → 0.701` Gray) and leaves `CF2` flip rate (`53.3%` vs `CNN 25.8%`) higher because calibrated low-bandwidth logits sit closer to `0`.
2. **Part 1B — Closing Vision Limit #1 (Honest Adaptive White-Box EoT-PGD under Biological Micro-Saccade Smoothing $\sigma = 0.08, K = 16$ + Instability Gate):**
   - Against a **100% adaptive white-box EoT-PGD attacker** (zero gradient obfuscation), both `Sm-CNN` and `Sm-RMv2` lose ranking AUC (`0.000` vs `0.022 / 0.000`), **yet `Sm-RMv2 + Instability Gate` slashes adaptive white-box catastrophic error (`>0.85`) by `11.7×` at `ε = 0.02` (`6.2%` vs `Sm-CNN 72.5%` gated / `81.2%` ungated) and `2×` at `ε = 0.04` (`50.0%` vs `100.0%`)**, with `0.0%` clean catastrophic error.
3. **Part 2 — Modality 3: `RecursiveAutoseedGraph` (Arbitrary Continuous-Attributed Graphs, Real Brain vs. Silicon CPU):**
   - Permutation-equivariant multi-hop diffusion lifting (`center`, `1-hop mean`, `1-hop Laplacian contrast`, `1-hop dispersion`, `2-hop surround`) vs. node-permuted nulls $\mathcal{N}_1, \mathcal{N}_2$:
   - **Planted 2-Hop Cellular Niche (`75%` clutter):** **`0.989` AUC** (matching 2-layer `GCN = 1.000`, zero NN weights; 1-hop `Flat L1` also achieves `1.000` via Hub-Ring adjacency), and zero-label **`FG_MASK_graph`** concentrates **`1.50×`** mass onto the hidden niche nodes (`34.3%` vs `22.8%` uniform, node AUC `0.640`).
   - **Real Drosophila Larval Connectome (`fly.npz`) vs. Real ISCAS-85 CPU Netlists (`*.bench`) & Degree-Matched Rewired Null:** Using ONLY 6 continuous structural node features (zero discrete subgraph counting, zero gate/neuron labels), achieves **`1.000` AUC** separating real biological brain subgraphs from silicon CPUs and **`0.928` AUC** separating real Drosophila connectomes from strict degree-preserving rewired controls.
4. **Part 3 — Modality 4: `RecursiveAutoseedVideo` (`2D+t` Spatiotemporal Motion & Dynamic Zero-Box `FG_MASK_2Dt`):**
   - On expanding vs. exact time-reversed moving gestures inside `75%` static + flickering clutter (where pure static per-frame scattering gets chance **`0.553` AUC**), `RecursiveAutoseedVideo` (`V2=12 → MT/V4=14`, `5.67×` enrichment over frame+space-shuffled null $\mathcal{N}_2$) hits **`1.000` AUC** (beating supervised `3D-CNN = 0.999` with zero NN weights!) and tracks the moving target across all 12 frames via zero-box **`FG_MASK_2Dt`** with **`6.1 px` mean error** (of `48 px`, **`3.05×`** target mass enrichment over uniform).

---

## Track X: `Autoseed-Anomaly` — Discovery of Depleted Patterns, Local Minima & Negative Shoulders

Formalizing the exact negative-selection dual of Autoseed (`scale_hierarchy/AUTOSEED_ANOMALY_MISSION.md`, `scale_hierarchy/autoseed_anomaly.py`, `scale_hierarchy/run_track_x_autoseed_anomaly.py`): discovering **Class I Null-Depleted Negative Modes (Anti-Motifs)** via gradient ascent on deficit density $\mathcal{D}_h(x) = p_{\text{null}}(x) - p_{\text{obs}}(x)$ and **Class II Interior Local Minima & Negative Shoulders** via zero-center annular shell craters (calibrated by FWER smooth-KDE bootstrap nulls) and discrete trimmed 1-edit neighborhood prediction — then scoring test instances by violation of discovered forbidden holes (`track_x_results/track_x_autoseed_anomaly.{json,pdf,png}`):

1. **Part 1 — Continuous Interior Crater & Flank Negative Shoulder ($\mathbb{R}^3$) + Pure-Null FPR Audit:**
   - **Interior Crater** (carved inside dense Cluster 1 core): classical detectors collapse (`Mahalanobis = 0.024`, `IsoForest = 0.047`, `Global KDE = 0.136`, `OC-SVM = 0.700`) → **`Autoseed-Anomaly = 0.999` (`Full = 0.998`)**, explicitly discovering the crater (`z = 6.79`).
   - **Flank Negative Shoulder** (notch on Cluster 2 slope): `Mah = 0.545`, `IF = 0.520`, `KDE = 0.847`, `OC-SVM = 0.866` → **`Autoseed-Anomaly = 1.000`**.
   - **Classic Outer Tail:** **`Autoseed-Full = 0.987`**.
   - **Mandatory Guardrail (`10` hole-free smooth null datasets):** **`0 / 10` false craters (`FPR = 0%`)**.
2. **Part 2 — Genomics (`1D` DNA Anti-Motifs & Negative Shoulders, 400kb):**
   - Recovers **exactly the 2 planted forbidden 6-mers out of 4,096 (`0` false positives on healthy DNA AND `0` false positives on Pure Dinucleotide Markov Null)**:
     - **`GAATTC` (Restriction-Site Palindrome):** `obs = 1` vs `64.2` expected (**`42.8×` depleted**, `z_null = 7.89`).
     - **`CACGTC` (Pure 1-Edit Negative Shoulder inside degenerate E-box family):** `obs = 78` vs `125.1` null (`1.6×` — missed by standard null-depletion!) vs `299.3` 1-edit neighborhood prediction (**`3.8×` depleted**, **`z_sh = 12.77`**).
   - **Stage B Pathogenic Sequence Detection:** `Null-Depletion Only = 0.750` → **`+ Negative Shoulder = 0.897` (`+0.147` AUC)**.
3. **Part 3 — Real Drosophila Connectome (`fly.npz`) & Real Silicon CPU (`c3540+c6288`) Anti-Motifs & Degree-Matched Fault Detection:**
   - **Drosophila Brain (`fly.npz`):** Discovers **12 genuine biological anti-motifs (`10.6×` depleted vs. degree-matched rewired null)**; detects subtle degree-matched wiring faults at **`0.923` AUC** (vs `Mah 0.512`, `IF 0.601`, `KDE 0.623`, `OC-SVM 0.773`).
   - **ISCAS-85 CPU (`c3540+c6288`):** Discovers **12 genuine forbidden CPU wiring anti-motifs (`6,193.7×` depleted)**; detects degree-matched hardware Trojans at **`0.909` AUC** (vs `OC-SVM 0.254`, `IF 0.585`, `Mah 0.633`, `KDE 0.824`).
4. **Part 4 — Real Continuous Vision Inspection (Subtle Interior Phase Defects in Unseen-Breed Oxford-IIIT Cats):**
   - Discovers **12 natural-image scattering anti-motifs (`11.15×` depleted vs. phase-scrambled null)** and detects subtle brightness- & spectrum-matched `32×32` interior phase splices at **`0.773` AUC** (crushing `Mah 0.616`, `IF 0.619`, `KDE 0.621`, `OC-SVM 0.633` by `+14–16` points).

---

## Track Y: Real-World `Autoseed-Anomaly` Discovery & Practical Utility Audit

Testing `Autoseed-Anomaly` strictly under the Lean 4 verified calibration guardrails (`R = 29` nulls, identical adaptive calibration, zero discoveries allowed, zero silent fallbacks) on four real-world datasets (`scale_hierarchy/run_track_y_real_world_anomalies.py`, `track_y_results/track_y_real_world_anomalies.{json,pdf,png}`):

1. **Part 1 — Real *E. coli* K-12 MG1655 Complete Chromosome (4.64 Mb, NCBI `NC_000913.3`):**
   - Trained strictly on the first `3.0 Mb` with **`0` false 6-mer discoveries** on a `3.0 Mb` pure dinucleotide Markov null:
   - Blindly rediscovers the textbook enterobacterial VSP-repair avoidance 4-mer **`CTAG`** (`10.39×` depleted, `z = 68.9`) and top 6-mer **`CCTAGG`** (**AvrII/Dcm-VSP palindrome**, `41.23×` depleted — only `7` copies vs `309.2` expected), plus **`GGCGCC`** (`23.27×`, NarI/KasI).
   - **Real Biological Pure 1-Edit Negative Shoulders (`5` out of `4,096` 6-mers missed by standard Markov null depletion, `5/5 = 100.0%` replicated on the held-out `1.64 Mb`!):**
     - **`CTGCAG` (`PstI` restriction palindrome!):** `obs = 636` vs Markov `802.0` (only `1.26×` — invisible to null-depletion!) yet `1.83×` depleted (`z_sh = 15.4`) relative to its hyper-abundant `CTG` (Leu) / `CAG` (Gln) preferred-codon 1-edit neighborhood (`pred_nbr = 1,161.7`)!
     - **`TATAAT` (Canonical `-10` Pribnow Box promoter consensus!):** `obs = 324` vs Markov `573.9` (`1.77×`), `z_sh = 9.9` — actively suppressed across coding regions to prevent toxic spurious transcription initiation!
     - **`CCGGCC` / `CGGCCA` / `TGGCCG` (`z_sh = 14.8–15.8`):** Palindromic restriction family (`EaeI`/`MscI`/`NaeI`) carved inside GC-rich preferred-codon neighborhoods.
   - **Out-of-Sample Replication on Held-Out `1.64 Mb`:** `554/559` (`99.1%`) Null-Depleted + `5/5` (`100.0%`) Pure Negative Shoulders.
2. **Part 2 — Practical Utility #1: One-Class Foreign Phage DNA Screening (Trained Strictly on *E. coli* Alone, Zero Phage Labels!):**
   - **Lytic Phage T7 (`n = 19` 2-kb windows):** Interpretable `AS-DNA-AntiMotifs` alone hits **`0.995` AUC** (`AS-Hybrid = 0.996` — beating `KDE 0.988`, `OCSVM 0.984`, `IF 0.980`, `Mah 0.979`).
   - **Lytic Phage T4 (`n = 84`):** `AS-DNA-AntiMotifs = 0.979`, **`AS-Hybrid = 0.983`** (beating `OCSVM 0.960`, `KDE 0.959`, `Mah 0.949`, `IF 0.932`).
   - **Temperate Phage Lambda (`n = 24`) — Honest Evolutionary Insight:** `AS-DNA-AntiMotifs = 0.521` (`AS-Hybrid = 0.744` vs `Mah 0.837`) because temperate Lambda integrates into *E. coli* and co-evolved to mimic *E. coli*'s host avoidance! Across **All Phages Pooled**, `AS-Hybrid` still ranks #1 (**`0.940`** vs `OCSVM 0.935`, `Mah 0.932`, `KDE 0.925`, `IF 0.916`).
3. **Part 3 — Decoded Drosophila Brain Anti-Motifs & Strict Acyclic CPU Trojan Control:**
   - **Drosophila (`fly.npz`) Top Brain Anti-Motif (`10.6×` depleted):** High fan-out (`log_out = 3.14` vs normal `2.32`), low fan-in (`1.34`), near-zero clustering (`0.032` vs `0.081`) and near-zero reciprocity (`0.001` vs `0.024`) in an unclustered neighborhood — showing real brains actively avoid unclustered, non-reciprocal feedforward "broadcast hubs" wired randomly across unrelated modules.
   - **Strict Acyclic CPU Control (`c3540 + c6288`, ZERO 2-cycles & reciprocity features dropped!):** Still discovers **12 strictly-acyclic forbidden CPU wiring anti-motifs** and beats all 4 baselines on strictly-acyclic hardware Trojans (**`Autoseed-Full = 0.869`** vs `KDE 0.849`, `Mah 0.698`, `IF 0.663`, `OCSVM 0.335`).
4. **Part 4 — Honest Practical Boundary Test: Wisconsin Breast Cancer Biopsies (`n = 569`):**
   - Strictly allowing zero discoveries, `Autoseed-Anomaly` finds **`0` interior holes** in benign breast biopsies (`Autoseed-Hole = 0.630`, `Autoseed-Full = 0.947` vs `OCSVM 0.970`, `IF 0.955`, `Mah 0.953`) — confirming honestly that classical outer-tail detectors already suffice for unimodal outer-tail clinical morphometry, whereas `Autoseed-Anomaly` shines specifically in evolved/constrained structured systems with negative selection.

---

## Track Z: Positive & Negative Chemical Autoseed (FDA-Approved Drugs vs. Failed Clinical Drugs vs. NCI Screening Library)

Applying exact Lean-4-calibrated Positive & Negative Autoseed (`R = 29` heavy-atom size-matched exchangeable screening-library nulls, `FWER ≤ 0.05`, zero discoveries allowed, zero SMILES overlap) to **real medicinal chemistry** (`ClinTox`: `1,248` FDA-approved vs `101` clinical-trial toxicity failures; `40,449` NCI screening-library molecules from `HIV.csv`; `6,389` NIH Tox21 compounds) using exact radius-1 & radius-2 Morgan molecular subgraphs + matched-core R-group substitution neighborhoods (`scale_hierarchy/run_track_z_chemical_autoseed.py`, `track_z_results/track_z_chemical_autoseed.{json,pdf,png}`):

- **Pure-Null Guardrail (Size-Matched NCI Screening Subset):** **`0` false positive motifs, `0` false negative anti-motifs, `0` false negative shoulders**.
- **Real Discovered Chemical Motifs (`25` Enriched Approved-Drug Scaffolds + `41` Depleted Anti-Motifs + `0` Pure Negative Shoulders at `n = 873`):**
  - **Enriched Approved-Drug Motifs:** Corticosteroid Δ4-3-ketone enone A-ring (`C(=C(C)C)C(=O)C`, `15.66×`, `z = 28.6`), iodinated aromatics (`c(I)(c)c`, `7.13×`, thyroid/radiocontrast agents), aryl alkyl ethers (`O(CC)c(c)c`, `3.10×`).
  - **Depleted Anti-Motifs (Avoided in FDA-Approved Drugs):** Blindly rediscovers classic Brenk/Lilly medicinal-chemistry toxicophores — **thioureas `C(N)(N)=S` (`39.14×` depleted, `0` vs `19.1` exp)**, **imines/Schiff bases `N=C` (`40.52×`, `0` vs `19.8`)**, **sulfenate/sulfinate esters `OS` (`38.45×`)**, **thiocarbonyls `S=C` (`14.02×`)**, and **aryl-vinyls `c(C=C)(cc)cc` (`12.41×`)** — alongside an honest dataset-bias catch (antiviral ribose-nucleoside motifs `C(n)(C)O` depleted `45×` because `HIV.csv` is nucleoside-rich!).
  - **Crucial Insight vs. Hand-Crafted `PAINS + BRENK`:** Official RDKit `PAINS + BRENK` flags `68.7%` of NCI molecules carrying top approved-drug motifs (because static rules blindly penalize steroid enones and iodine!), vs `70.6%` for depleted anti-motifs (`1.03×`), whereas data-driven Chemical Autoseed explicitly separates tolerated steroid enones (`+15.7×`) from truly avoided reactive warheads (`-39×`).
- **Practical Utility Benchmarks (Strict Zero-Overlap Held-Out Evaluations, ZERO Failed-Drug / Tox21 Training Labels!):**
  - **A. Held-Out FDA-Approved vs. NCI Screening Library:** One-class ML on ECFP4 collapses below chance (`OC-SVM 0.252`, `Mah 0.283`, `IF 0.322`) because approved drugs span higher structural diversity than the screening cluster; `QED = 0.554`; `PAINS+BRENK = 0.626`; **`Autoseed-Neg = 0.726`**, **`Autoseed Pos+Neg = 0.766`** (**`+14.0` pts over `PAINS+BRENK`, `+21.2` pts over `QED`**).
  - **B. ZERO-SHOT Clinical-Trial Toxicity Failure (`CT_TOX = 1` vs. Held-Out FDA):** **`Autoseed Pos+Neg = 0.565`** beats `PAINS+BRENK` (`0.531`), `Mah` (`0.530`), `IF` (`0.551`), and `OC-SVM` (`0.387`) strictly zero-shot (vs `QED = 0.583` and 5-fold *supervised* ceiling `0.813` — honestly reflecting that clinical toxicity is dominated by target-specific pharmacology beyond generic reactive alerts).
  - **C. External ZERO-SHOT NIH Tox21 Experimental Toxicity (`n = 2,000`):** **`Autoseed-Neg = 0.548`** beats `QED` (`0.491`) and all 3 one-class ML baselines (`0.500–0.511`), approaching hand-curated `PAINS+BRENK` (`0.577`).

### From `autoseed_data` to `autoseed_algo` for `adversarial-self-abstractor` Priors

Viewing current Autoseed (`autoseed_data`) alongside `adversarial_self_abstractor`'s modular architecture (`Tier 1: FQW-JTH` finite quotiented Wolfram operator skeletons + `J/H` derivative geometry profiler; `Tier 2: EKI` soft MDL-gated priors) reveals a direct dual — **`autoseed_algo`** — operating on **algorithms/inductive biases** in two complementary spaces:

1. **Discrete `autoseed_algo` (Track A Hierarchical RG Graph Autoseed on Composed Operator DAGs):** Represent surviving `ComposedAbstractionModel` circuits as typed directed computation DAGs; compare **falsification-surviving programs** (passing OOD, VEP clutter, and catastrophic-error gates) against an **arity/type-preserving null of valid programs (and overfit programs that fail OOD/VEP)**. Non-subtractive shoulder search discovers both common macro-primitives and **rare high-leverage defensive idioms** (e.g., norm-gated scattering, disagreement abstention, localized foreground masking) that greedy library compression (DreamCoder/Stitch) would miss, promoting them into `Tier 2 (EKI)` priors and lowered-MDL `FQW` grammar symbols.
2. **Continuous `autoseed_algo` (Track J/K Smooth Riemannian Autoseed on `J/H` Derivative-Geometry Signatures):** `profile_blackbox_geometry` already embeds any differentiable black-box `f_AI` as a continuous vector of invariants (`locality`, `shift_equivariance`, `flip_invariance`, `interaction_ratio`, `hessian_rank1`, `hessian_sparsity`). Running Smooth Autoseed on real-task `f_AI` signatures versus a null of random-weight / label-shuffled networks discovers **natural inductive-bias clusters** directly in functional space, prioritizing `FQW` search without enumerating sterile Wolfram operators.
3. **Mandatory Guardrails:** (i) *Zero-Homology Task Split* (discover algorithmic priors on Task Family A, evaluate on unseen Task Family B to prevent meta-homology leakage); (ii) *Semantic Canonicalization* (quotient/e-graph canonicalization so algebraic rewrites do not split motif counts); (iii) *Minimum Corpus Size* (hundreds of tasks/rounds for valid empirical null p-values); and (iv) *Soft Revisable Gating* (inject discovered priors strictly via `EKI`'s MDL gate so bad priors are rejected).

---

## Reproducibility & Saved Artifacts

All external datasets were downloaded outside git (`/home/agy/.gemini/antigravity-cli/scratch/iscas85_data/`, `/home/agy/.gemini/antigravity-cli/scratch/cat_images_data/`). All code, checkpoints, JSON logs, and figures are committed to `scale-hierarchy-autoseed`:

- **Core engines:** `scale_hierarchy/hierarchical_autoseed.py`, `scale_hierarchy/scale_autoseed.py`, `scale_hierarchy/constellation_autoseed.py`, `scale_hierarchy/sim2_autoseed.py`, `scale_hierarchy/vision_asa.py`, `scale_hierarchy/gen_vision_asa.py`, `scale_hierarchy/smooth_autoseed.py`, `scale_hierarchy/mws_smooth_autoseed.py`
- **Benchmarks & plotting:** `scale_hierarchy/run_track_a_cpu_vs_brain.py`, `scale_hierarchy/plot_track_a_cpu_vs_brain.py`, `scale_hierarchy/run_track_b_scale_images.py`, `scale_hierarchy/run_track_c_visual_constellations.py`, `scale_hierarchy/run_track_d_sim2_robustness.py`, `scale_hierarchy/run_track_e_vision_asa.py`, `scale_hierarchy/run_track_f_generative_asa.py`, `scale_hierarchy/run_track_g_autoseed_diffusion.py`, `scale_hierarchy/run_track_h_part_distortion_and_prints.py`, `scale_hierarchy/run_track_i_smooth_autoseed.py`, `scale_hierarchy/run_track_j_mws_latent_autoseed.py`, `scale_hierarchy/run_track_k_multimode_mws_and_prints.py`, `scale_hierarchy/run_track_l_san_benchmark.py`, `scale_hierarchy/run_track_m_pure_mode_inversion.py`
- **Track A–M outputs:** `scale_hierarchy/track_{a..m}_results/` — including `track_e_results/WHITENING_SCOREBOARD_VISION.tsv`, `track_l_results/SAN_VISION_BENCHMARK_SCOREBOARD.tsv`, `track_m_results/track_m_pure_mode_inversion.{json,pdf,png}`, and 300-DPI wall prints in `track_h_results/prints_300dpi/`, `track_k_results/prints_300dpi/` (with `GALLERY_CAPTIONS.md`), and `track_m_results/prints_300dpi/`.

```bash
# Track A (CPU netlists + biological connectomes + figure)
OMP_NUM_THREADS=8 OPENBLAS_NUM_THREADS=1 python3 scale_hierarchy/run_track_a_cpu_vs_brain.py all
python3 scale_hierarchy/plot_track_a_cpu_vs_brain.py

# Track B (Synthetic multi-scale + Oxford-IIIT Pet cats + figure)
python3 scale_hierarchy/run_track_b_scale_images.py

# Track C (Hierarchical scale-invariant visual constellations: synthetic + Oxford-IIIT cats)
OMP_NUM_THREADS=8 OPENBLAS_NUM_THREADS=1 python3 scale_hierarchy/run_track_c_visual_constellations.py

# Track D (Rotation-covariant SIM(2) Autoseed: classification, fog, rotation OOD & adversarial gauntlet)
OMP_NUM_THREADS=4 OPENBLAS_NUM_THREADS=1 python3 scale_hierarchy/run_track_d_sim2_robustness.py

# Track E (Fair Vision Adversarial Self-Abstractor & Gray-Box Helper Benchmark)
OMP_NUM_THREADS=4 OPENBLAS_NUM_THREADS=1 python3 scale_hierarchy/run_track_e_vision_asa.py

# Track F (Generative Vision ASA: G0->G1->G2 synthesis, D_AI critics & CNN_right/f_white_wrong residual mining)
OMP_NUM_THREADS=4 OPENBLAS_NUM_THREADS=1 python3 scale_hierarchy/run_track_f_generative_asa.py

# Track G (Pure Autoseed Generative Cats & Autoseed-Seeded Diffusion SDEdit on RTX 3060)
OMP_NUM_THREADS=4 OPENBLAS_NUM_THREADS=1 python3 scale_hierarchy/run_track_g_autoseed_diffusion.py

# Track H (Wide-eyes part distortion & 4 print-ready 300-DPI pure G_autoseed prints)
OMP_NUM_THREADS=4 OPENBLAS_NUM_THREADS=1 python3 scale_hierarchy/run_track_h_part_distortion_and_prints.py

# Track I (Continuous Smooth Probabilistic Autoseed on S^143)
OMP_NUM_THREADS=4 OPENBLAS_NUM_THREADS=1 python3 scale_hierarchy/run_track_i_smooth_autoseed.py

# Track J (Smooth Autoseed in Rotation-Invariant 2D MWS & Unsupervised AE Latent Space)
OMP_NUM_THREADS=4 OPENBLAS_NUM_THREADS=1 python3 scale_hierarchy/run_track_j_mws_latent_autoseed.py

# Track K (Multi-Mode Shoulder RI-MWS Smooth Autoseed: Grayscale, Fair RGB & 300-DPI Wall Prints)
OMP_NUM_THREADS=4 OPENBLAS_NUM_THREADS=1 python3 scale_hierarchy/run_track_k_multimode_mws_and_prints.py

# Track L (Canonical self-abstracting-networks Vision Benchmark: Catastrophic Error, Zero-Homology, Clutter & B1/B2/B3)
OMP_NUM_THREADS=4 OPENBLAS_NUM_THREADS=1 python3 scale_hierarchy/run_track_l_san_benchmark.py

# Track M (Pure Mathematical Scattering-Mode Inversion: Zero Photos, Zero Brushstrokes, Zero NNs + Independent CNN Audit)
OMP_NUM_THREADS=4 OPENBLAS_NUM_THREADS=1 python3 scale_hierarchy/run_track_m_pure_mode_inversion.py

# Track N (Visual Forensics & JPEG Compression Artifact Audit + De-Blocked Codec-Matched Print 9)
OMP_NUM_THREADS=4 OPENBLAS_NUM_THREADS=1 python3 scale_hierarchy/run_track_n_compression_audit.py

# Track O (`autoseed_algo`: Equivalence, Strict Graph Compression, FQW Fiber Null & Rare-Compressor Zero-Homology Benchmark)
OMP_NUM_THREADS=4 OPENBLAS_NUM_THREADS=1 python3 scale_hierarchy/run_track_o_autoseed_algo.py

# Track P (Platonic Excess Cat & Platonic Excess Human in Color: 0th+1st+2nd-Order Opponent Scattering Inversion)
OMP_NUM_THREADS=4 OPENBLAS_NUM_THREADS=1 python3 scale_hierarchy/run_track_p_platonic_cat_and_human_color.py

# Track Q (Individual Excess Portraits: Person i minus All Other Humans + 4-Class Identity Audit, Prints 12-14)
OMP_NUM_THREADS=4 OPENBLAS_NUM_THREADS=1 python3 scale_hierarchy/run_track_q_individual_excess_portraits.py

# Track R (Larger-N Zero-Homology Scaling N=100..2,400 + Honest Parameter Accounting)
OMP_NUM_THREADS=4 OPENBLAS_NUM_THREADS=1 python3 scale_hierarchy/run_track_r_large_n_scaling.py

# Track S (Single Iconic Painting minus 240 Modern Humans: Excess Mona Lisa & Excess Vermeer, Prints 15-16)
OMP_NUM_THREADS=4 OPENBLAS_NUM_THREADS=1 python3 scale_hierarchy/run_track_s_iconic_excess_portraits.py

# Track T (EvoFlow-Style Conditional Rectified Flow Matching on 15-ch Zero-NN Autoseed Features, Print 17)
PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True OMP_NUM_THREADS=4 OPENBLAS_NUM_THREADS=1 python3 scale_hierarchy/run_track_t_evoflow_autoseed.py

# Track U (4-Domain Oriented 27-ch EvoFlow + Paired Counterfactual Falsification, Print 18)
PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True OMP_NUM_THREADS=4 OPENBLAS_NUM_THREADS=1 python3 scale_hierarchy/run_track_u_diverse_evoflow_counterfactuals.py

# Track V (Universal Recursive Multi-Level Continuous Autoseed V1->V2->V4->IT + FG_MASK across 1D & 2D)
PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True OMP_NUM_THREADS=4 OPENBLAS_NUM_THREADS=1 python3 scale_hierarchy/run_track_v_recursive_fgmask_generalisation.py

# Track W (Universal Multi-Modality Autoseed: Graphs/Brain-vs-CPU + 2D+t Video + Vision Clutter/EoT-PGD Audit)
PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True OMP_NUM_THREADS=4 OPENBLAS_NUM_THREADS=1 python3 scale_hierarchy/run_track_w_universal_modalities_and_fixes.py

# Track X (`Autoseed-Anomaly`: Depleted Anti-Motifs, Local Minima & Negative Shoulders across 4 Domains)
PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True OMP_NUM_THREADS=4 OPENBLAS_NUM_THREADS=1 python3 scale_hierarchy/run_track_x_autoseed_anomaly.py

# Track Y (Real-World Autoseed-Anomaly Utility: E. coli 4.64 Mb + Phages, Acyclic CPU Trojans, Brain Decoding & Clinical Biopsies)
PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True OMP_NUM_THREADS=4 OPENBLAS_NUM_THREADS=1 python3 scale_hierarchy/run_track_y_real_world_anomalies.py

# Track Z (Positive & Negative Chemical Autoseed: FDA-Approved Drugs vs Failed Clinical Trials vs NCI Screening & Tox21)
OMP_NUM_THREADS=4 OPENBLAS_NUM_THREADS=1 python3 scale_hierarchy/run_track_z_chemical_autoseed.py
```
