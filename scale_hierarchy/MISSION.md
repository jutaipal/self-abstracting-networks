# Mission: Scale-Invariant & Hierarchical Autoseed (`scale-hierarchy-autoseed`)

**Branch:** `scale-hierarchy-autoseed` (branched from `connectome-extension@da18eb4`; `main` untouched)  
**Engine:** `autoseed_graph` v0.1.7+ ([`jutaipal/autoseed_graph`](https://github.com/jutaipal/autoseed_graph))

---

## 1. Scientific Objective

Generalise the **Autoseed** local-maximum motif-discovery paradigm (Nitta et al., *eLife* 2015) beyond fixed-size $k$-mers and single-scale subgraphs along two orthogonal axes of **scale invariance**:

1. **Track A — Hierarchical Graph Self-Abstraction (Renormalisation-Group Scale Invariance):**  
   Can recursive **discover $\to$ contract into typed super-nodes $\to$ re-discover** recover multi-level functional hierarchies (*motifs of motifs of motifs*) without supervision or prior module definitions?
   - **Controlled ground truth (CPU gate-level wirings):** Digital logic netlists (open-source **ISCAS-85** benchmark circuits such as `c6288` 16×16 array multiplier, `c880` 8-bit ALU, `c499`/`c1355` ECAT/ALU, plus exact synthesized 16-bit CPU ALU / register-file / multiplier netlists) have exact known 3–4-level hierarchies:
     $$\text{Level 0 (Gates)} \to \text{Level 1 (Half-Adder, 2:1 MUX, Latch)} \to \text{Level 2 (Full-Adder, 4:1 MUX, Flip-Flop)} \to \text{Level 3 (Adder Chain / Array / ALU Slice)}.$$
   - **Biological comparison (Connectomes vs. CPUs vs. RNNs):** Apply the *exact same* hierarchical contraction engine to **larval *Drosophila*** (`fly.npz`, 2,952 neurons) and **adult *Drosophila* FlyWire v783** (Olf+LH+MB+DN & 12.5k Central Brain) to test a sharp falsifiable question:
     > **Hypothesis A:** Do animal brains exhibit CPU-like multi-level hierarchical composition (enriched Level-2+ "circuits of circuits" surviving super-graph nulls), or are biological connectomes predominantly **1-level mesoscale modules ($k = 5\text{–}8$)** wired non-repetitively into whole-brain pathways?

2. **Track B — Geometric Isometric Scale-Invariant Autoseed on 2D Images:**  
   Can a pure Autoseed local-maximum engine (no neural network, no gradient descent) discover recurring visual parts — culminating in **real cat parts** (ears, eyes, nose/mouth triangles, whiskers) — invariant to translation, reflection, and **uniform isometric scaling ($x \mapsto s \cdot x$)**?
   - **Representation ("image DNA alphabet" + isometric scale pyramid):** Quantize images into local oriented contour/edge primitives (invariant to illumination and fur color) across a geometric scale ladder $s \in \{1, \sqrt{2}, 2, 2\sqrt{2}, 4\times\}$.
   - **Scale-space Autoseed:** Extend `kmer_nd`'s Huddinge-1 neighbourhood with **1-step scale shifts ($s \to s \pm 1$)**, calibrated against **spatial-autocorrelation-preserving nulls** (phase-/block-randomized & orientation-shuffled images) with **cross-scale vertical-shard pruning** and **scale-normalized excess / information gain**, producing interpretable 2D **Visual Patch-PWMs**.
   - **Staged validation:**
     - **B1 (Synthetic multi-scale ground truth):** Planted multi-scale geometric parts ("synthetic cat faces": triangular ears, circular eyes, whisker fans) across $1\times\text{–}4\times$ scale variation in cluttered scenes + pure-noise nulls.
     - **B2 (Real natural images — cats vs. non-cats):** Blind discovery on held-out real cat face photos vs. matched non-cat/natural-image controls, measuring whether discovered visual PWMs correspond to recognizable anatomical parts and generalize out-of-sample (train cats $\to$ held-out cats vs. non-cats).

---

## 2. Falsifiable Hypotheses, Negative Controls & Failure Criteria

In the spirit of `self-abstracting-networks`, negative results and capability boundaries will be reported with the same rigor as positive results:

| Track | Primary Success Criterion | Mandatory Negative Controls | Honest Failure / Surrender Criterion |
|---|---|---|---|
| **A (CPU Hierarchy)** | Blindly recover $\ge 2$ hierarchical levels on ISCAS-85 / CPU ALU netlists (`Gates -> Half-Adder/MUX -> Full-Adder/Adder-chain`) with calibrated FWER $\alpha = 0.05$ at every level. | Rewired gate netlists (degree + gate-type + reciprocity preserving) must yield **0** Level-1 and **0** Level-2 abstractions ($\text{FWER} \le 0.05$). | If greedy non-overlapping contraction fragments genuine Level-2 structures (e.g. overlapping Half-Adders sharing a gate), diagnose the overlap obstruction explicitly rather than hiding it with ad-hoc hacks. |
| **A (Brain Hierarchy)** | Run the *identical* Level-1 $\to$ Level-2+ pipeline on larval & adult *Drosophila* connectomes (with hemisphere + Dale + lineage super-graph nulls). | Rewired connectome super-graphs & matched trained RNNs must yield **0** Level-2 abstractions. | Finding **0** significant Level-2 super-motifs in *Drosophila* while finding strong Level-2/3 super-motifs in CPUs is a *valid scientific result*, not a bug to engineer away. |
| **B1 (Synthetic Scale-Space)** | Recover all planted geometric parts across $1\times\text{–}4\times$ isometric scaling with high precision/recall and clean cross-scale deduplication (one scale-invariant PWM per part, not 5 redundant scale copies). | Pure spatial-noise / phase-scrambled scenes must yield **0** false parts ($\text{FWER} \le 0.05$). | If raw-count scale bias causes small patches to always dominate large parts despite scale normalization, report the exact scaling law failure and fix via bits-saved / MDL normalization before proceeding to real images. |
| **B2 (Real Cat Parts)** | Discover interpretable visual PWMs on training cat images that localize ears/eyes/nose on **held-out** cat photos and show statistically significant enrichment on held-out cats vs. non-cat controls. | Phase-randomized cat images + held-out non-cat natural images (matched edge density). | If rigid quantized contour patches cannot capture deformable/3D-rotated cat parts beyond generic corners/curves, report that exact representational wall honestly (quantifying enrichment on cats vs. non-cats) rather than cherry-picking detections. |

---

## 3. Execution Plan

1. **Commit `MISSION.md` & record prompt** on `scale-hierarchy-autoseed` / `prompts`.
2. **Track A1 — Hierarchical Autoseed (`hierarchical_autoseed.py`) on CPU Netlists:**
   - Implement exact port-preserving super-node contraction + multi-level calibrated Autoseed (`vertical_shard=True`, `neighbourhood="edit"`).
   - Validate on pure-null netlists (empirical FWER), synthesized 16-bit ALU / Ripple-Carry Adder / Array Multiplier netlists, and public **ISCAS-85** benchmark netlists (`c6288`, `c880`, `c499`, `c432`).
3. **Track A2 — CPU vs. *Drosophila* Brain vs. RNN Hierarchy Comparison:**
   - Run the exact same multi-level engine on larval *Drosophila*, FlyWire v783 Olf+LH+MB+DN, FlyWire v783 Central Complex, and matched RNNs; compare hierarchical depth (`L0 -> L1 -> L2 -> L3`) and compression ratios.
4. **Track B1 — Scale-Invariant 2D Geometric Autoseed (`scale_autoseed.py`) on Multi-Scale Synthetic Scenes:**
   - Implement oriented-contour quantization, isometric scale pyramid, scale-space Huddinge-1 local maxima with scale-normalized excess + cross-scale vertical-shard suppression, and fuzzy Visual Patch-PWMs.
   - Validate on pure-noise nulls and planted multi-scale ($1\times\text{–}4\times$) geometric scenes.
5. **Track B2 — Real Cat Face Part Discovery (Train/Test Out-of-Sample Split vs. Non-Cat Controls):**
   - Run `scale_autoseed` on real cat photos (train split), visualize top discovered Patch-PWMs and their overlaid localizations on held-out test cats, and quantify held-out enrichment on cats vs. non-cats and phase-scrambled controls.
6. **Report & Visual Figures:**
   - Visually verify every figure, write `SCALE_HIERARCHY_REPORT.md`, commit all scripts/checkpoints/reports to `scale-hierarchy-autoseed`, and promote validated core modules to `autoseed_graph` if warranted.
