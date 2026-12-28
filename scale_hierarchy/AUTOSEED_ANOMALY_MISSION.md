# Mission: `Autoseed-Anomaly` — Principled Discovery of Depleted Patterns, Local Minima & Negative Shoulders

## 1. Scientific Motivation: Why Standard Anomaly Detection Misses Forbidden Structure

Classical anomaly detection (Isolation Forests, One-Class SVMs, Mahalanobis distance, Autoencoder reconstruction error, global KDE thresholding) rests on a single geometric assumption: **anomalies live in the sparse outer tail** of the normal data distribution ($p_{\text{obs}}(x) \ll 1$).

In natural, biological, and engineered systems evolved or designed under hard constraints, some of the most dangerous anomalies do **not** sit in the outer tail — they sit inside **forbidden craters (local minima)** or **negative shoulders** carved *inside* high-density regions of the feature space:

1. **Genomics & Synthetic Biology:** Bacterial restriction-site avoidance (palindromes severely depleted relative to GC/dinucleotide Markov nulls), toxic cryptic splice sites, lethal frameshift poisons, and **negative-selection variants** sitting 1 edit away from an abundant functional motif (a *negative shoulder* on the flank of a giant positive peak).
2. **Neuroscience & Connectomics:** **Anti-motifs** actively suppressed by homeostatic plasticity and Dale's law (e.g., runaway excitatory feedback loops predicted to be abundant under degree-preserving random wiring, yet systematically absent in healthy brains; their appearance signals epileptogenic pathology).
3. **Hardware & Software Verification:** Illegal combinational race-hazard or feedback subcircuits avoided in valid CPU netlists; a single instance violating a forbidden hole flags a design bug, fault injection, or hardware Trojan.
4. **Industrial & Medical Vision Inspection:** Subtle local phase disruptions, dead textures, or tampering patches whose brightness and global statistics match healthy tissue/surfaces, yet occupy a depleted local hole in scattering/constellation space.

In all four regimes, a test point falling into a **forbidden interior crater or negative shoulder** has **low Mahalanobis distance, normal reconstruction error, and normal isolation depth** — blinding conventional outlier detectors.

---

## 2. Mathematical Formulation (Exact Dual of Positive Autoseed)

Given a continuous feature field $Z_{\text{obs}} \subset \mathbb{S}^{D-1}$ (or discrete k-mer / graph neighborhood counts) from a **healthy/normal population** and $R$ replicates from a **level-matched structural null $\mathcal{N}$** (dinucleotide Markov null for 1D sequences, degree-preserving rewiring for graphs, phase-scrambled / tile-shuffled nulls for continuous vision/manifolds), `Autoseed-Anomaly` discovers **two distinct classes of forbidden structure**:

### Class I — Null-Depleted Negative Modes (Global Anti-Motifs)
Define the **Deficit Density** (exact sign-flip of Smooth Autoseed's excess density):
$$\mathcal{D}_h(z) = p_{\text{null}, h}(z) - p_{\text{obs}, h}(z)$$
Non-subtractive Riemannian gradient ascent on $\mathcal{D}_h(z)$ on $\mathbb{S}^{D-1}$ (seeded from null support points where $p_{\text{null}, h}(z) > \tau_{\text{support}}$ so empty outer void is **never** mistaken for active depletion!) discovers local maxima of deficit $z^{(-)}_k$ where the structural null predicts dense occupancy yet normal data is systematically absent:
- **Depletion Fold-Change:** $\text{Depl}_k = \frac{\bar{p}_{\text{null}}(z^{(-)}_k)}{p_{\text{obs}}(z^{(-)}_k) + \epsilon} > 1$
- **Empirical Null Calibration:** $p_{\text{emp}}^{(-)} = \frac{1 + \#\{r : \mathcal{D}_{h}^{(r)}(z^{(-)}_k) \ge \mathcal{D}_{h}^{\text{obs}}(z^{(-)}_k)\}}{1 + R}$ (testing observed depletion against finite-sample fluctuations of the null!).

### Class II — Local Minima & Negative Shoulders (Interior Craters & Flank Notches)
A forbidden variant sitting **immediately adjacent to an abundant normal mode** (e.g., 1 mutation from a huge positive motif) may still have **elevated** raw density $p_{\text{obs}}(z) > p_{\text{null}}(z)$ due to kernel spillover from its giant neighbor! To detect it without subtracting the neighbor, we invert the **Autoseed local-slope principle**:

- **Continuous Annular Laplacian / Crater Deficit on $\mathbb{S}^{D-1}$:**
  Compare local inner-core density $p_{\text{obs}, h_{\text{in}}}(z)$ against the **surrounding geodesic annulus** $p_{\text{obs}, \text{ring}}(z)$ (weighted over spherical shells at distance $d \in [h_{\text{in}}, h_{\text{out}}]$):
  $$\mathcal{C}(z) = \hat{p}_{\text{annulus}}(z) - p_{\text{obs}, h_{\text{in}}}(z)$$
  - At a smooth peak or flat plateau, $\mathcal{C}(z) \le 0$.
  - At an **interior local minimum** OR a **negative shoulder notch** on the flank of a peak, the surrounding annulus is denser than the core ($\nabla^2_{\mathbb{S}} p_{\text{obs}}(z) > 0$), making $\mathcal{C}(z) \gg 0$!
- **Discrete Sequence / Graph Parallel-Edit Negative Shoulder:**
  For any discrete motif $m$ with 1-edit neighborhood $\mathcal{B}_1(m)$, predict its expected count $\hat{c}_{\text{nbr}}(m)$ from its parallel edit neighbors (using the **geometric/trimmed mean** of 1-edit neighbors so a single giant neighbor does not create false dips on neutral variants, calibrated by bootstrap/null variance!). A motif with $c_{\text{obs}}(m) \ll \hat{c}_{\text{nbr}}(m)$ and $z_{\text{shoulder}} < -z_\alpha$ is a **validated negative shoulder**!

---

## 3. Two-Stage Practical Workflow: Discovery → Mechanistic Anomaly Scoring

1. **Stage A (Unsupervised Forbidden-Hole Discovery on Normal Data Only):**
   Discover statistically falsified Negative Modes $\mathcal{M}^{(-)} = \{(v_k, h_k, \text{Depl}_k, p_k)\}$ and Negative-Shoulder Craters $\mathcal{S}^{(-)} = \{(u_j, r_j, \mathcal{C}_j, p_j)\}$ strictly on normal/healthy training data.
2. **Stage B (Instance-Level Violation Scoring with Mechanistic Explanation):**
   Given a test instance $x$, score how strongly $x$ **falls into any discovered forbidden hole**:
   $$A_{\text{hole}}(x) = \max_{k \in \mathcal{M}^{(-)} \cup \mathcal{S}^{(-)}} \text{weight}_k \cdot K_{h_k}(x, z_k^{(-)})$$
   Combined optionally with tail distance for full-spectrum coverage (`Autoseed-Anomaly Full = Hole Violation + Tail Score`), every alert carries an **explicit mechanistic explanation**: *which forbidden anti-motif or negative shoulder was violated, and by how many fold it is depleted in normal data*.

---

## 4. Mandatory Scientific Guardrails (Preventing "False Knowns" / Sampling-Zero Mirages)

1. **Support-Floor Gate (No Empty-Space Mirages):** A point in empty space where *both* $p_{\text{obs}} \approx 0$ and $p_{\text{null}} \approx 0$ is **not** a depleted anti-motif; candidates must exceed a minimum expected null/annulus support floor.
2. **Pure-Null False-Positive Audit (Mandatory):** Every `Autoseed-Anomaly` detector MUST be run on smooth **crater-free null datasets** (Gaussian / von Mises-Fisher / Markov / degree-rewired nulls with zero planted holes) to verify empirical false-positive rate stays bounded ($\le \alpha$).
3. **Bootstrap / Empirical Null Calibration for Annular Craters:** Finite-sample sampling voids can mimic small craters in high dimensions; every annular crater $\mathcal{C}(z)$ MUST pass calibration against **smoothed-normal bootstrap replicates** (drawing $R$ datasets of size $N$ from a smooth KDE of the normal data so sampling gaps are explicitly modeled as the null!).
4. **Honest Benchmark Comparison:** Compare directly against **Isolation Forest**, **One-Class SVM**, **Mahalanobis Distance**, and **Global KDE** across synthetic interior craters/flank notches, 1D genomics, real connectomes/CPUs, and real continuous vision.
