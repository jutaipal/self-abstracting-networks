# Mission: Translating Existing Knowledge ($E$) into Data ($D$) — The Third Way

> **Objective (outcome-driven autonomy):** Test whether translating empirical existing knowledge $E$ (in vitro TF affinities, 3D steric/crystal geometry, evolutionary couplings, physical invariances) into **data-currency supervision $D_E$ co-fed continuously alongside real data $D$ ("feed the medicine with the food")** beats both:
> 1. **Pure end-to-end learning** from $D$ alone,
> 2. **Graph-bolted EKI** (`flagship`: fixed TF/contact side-channels bolted onto a neural graph), and
> 3. **Discrete between-cycle EKI** (`adversarial-self-abstractor`: candidate `EKIPrior` modules competing on frozen residuals).
>
> **Nothing here is sacred except predictive & interventional performance on the locked scoreboard.** If $E \to D$ translation fails to beat graph-bolted EKI or continuous Empirical-Bayes prior precision $\Lambda_\phi(E)$ at matched data, priors, and compute, record the exact stage of loss and discard it.

> **Scope & Prior-Art Notice:** Translating prior knowledge into training data or gradient supervision is established prior art across multiple fields: sim-to-real transfer and domain randomization, Physics-Informed Neural Networks (PINNs), knowledge distillation / teacher–student pseudo-labeling, input-gradient / explanation regularization ("Right for the Right Reasons"), multi-task auxiliary pretraining, continual replay, and Empirical Bayes hierarchical shrinkage. Nothing in this mission is claimed as a novel mathematical invention; the goal is to diagnose why naive $E \to D$ historically fails in genomics/protein modeling and test the failure-aware formulation on locked biological benchmarks.

---

## 1. Why Naive $E \to D$ Is a Well-Travelled Road—and Why It Historically Failed

"Turn existing knowledge $E$ into synthetic data $D_E$ and feed it to SGD" is **not** a new idea, and there are concrete reasons it fell out of favor compared with scaling real data $D$ (Sutton's *Bitter Lesson*):

1. **Sim-to-Real Label Poisoning (Same-Head Collision):** Generating synthetic $(x, \hat{y}_E)$ pairs from an incomplete or in vitro model $E$ (e.g., TF binding without chromatin/cofactors, or Rosetta $\Delta\Delta G$ without cellular degradation) and feeding them onto the **same cellular output head** $Y_{\text{cell}}$ injects conflicting labels. SGD either degrades calibration by averaging incompatible assays or learns a domain shortcut that isolates $D_E$ from $D_{\text{cell}}$ (zero transfer).
2. **Catastrophic Forgetting Under Sequential Feeding:** Pretraining on $D_E$ then fine-tuning on $D_{\text{cell}}$ ("medicine first, then food") causes large-$D$ IID gradients to overwrite rare-mechanism, 1-bp VEP, and 3D-contact directions learned from $E$. Conversely, fine-tuning on $D_E$ after $D_{\text{cell}}$ destroys cellular calibration.
3. **Unweighted Gradient Swamping & Output Collapse (Already Observed in This Repo):**
   - `dream-motifteach-cross-position-gpu@c00c6f5`: matching CNN attributions to PWMs gave **no predictive benefit** and compressed conditional readouts because sparse/weak motif matches exerted disproportionate teacher gradients relative to true causal hits.
   - `pilot/adapter-v3-160tf-snv-vep` (Wall 2): naive full-output `Cycle-0` null silence (`p_null.var()`) collapsed human lentiMPRA calibration (`HepG2 R² = 0.464`), whereas restricting the exact same null-data supervision to the **motif stem** (`0.02 * F.relu(s_null)^2`) swept `14/14` metrics over pure `HumanLegNet`.
4. **Static-Prior Staleness (Bitter-Lesson Ceiling):** A static synthetic dataset generated from a frozen $E$ becomes stale bias once real $D$ scales up, wasting model capacity fitting $E$'s errors instead of surpassing $E$.

---

## 2. Taxonomy of $E$: What Stays in the Graph vs. What Becomes $D_E$

Before translating $E \to D$, separate three types of existing knowledge that behave oppositely under scaling:

| Knowledge Class | Examples | Where It Belongs | Empirical Evidence in This Repo |
|---|---|---|---|
| **$E_{\text{law}}$** (Exact physical symmetries & forward operators) | Reverse-complement/strand equivariance, exact $O(L)$ steric Boltzmann DP, double-centered `.admc2` orthogonality, lateral competition | **Inside the graph** (differentiable architecture) | Positive scaling crossover on DREAM `6.64M` (`+0.0241 P_score` vs `pure_dir`); `+0.150 R²` in `meta-self-abstractor`. |
| **$E_{\text{data}}$** (Empirical measurements from other assays / physics) | HT-SELEX/ProBound $-\Delta\Delta G$, CAP-SELEX dimers, PDB `2QMT`/`1KX5` 3D contacts, evolutionary MSAs | **Translated into $D$-currency** (this mission) or continuous Empirical-Bayes prior precision $\Lambda_\phi(E)$ | Bolted 160-TF channels hit incompleteness cliffs & gauge flips; discrete cycle-EKI accepted **0 terms** on cold GB1 (`2QMT.pdb`) and GRB2. |
| **$E_{\text{hypothesis}}$** (Heuristic guesses / candidate mechanisms) | "Try FFT", "try 3-state folding", LLM-proposed candidate switches | **Search priority / initialization only** (never hard structure) | Unchecked candidates overfit shortcuts (`GB1` v1 FFT) or get starved on frozen residuals. |

---

## 3. The Failure-Aware Protocol: "Feed the Medicine with the Food"

To avoid the four classical failure modes of naive $E \to D$, every solver in this mission must respect five design invariants:

1. **Co-Fed Continuously Inside Every Training Step (Anti-Forgetting):** Never separate $D_E$ and $D_{\text{cell}}$ into sequential pretrain $\to$ fine-tune stages. Mix real batches $D_{\text{cell}}$ and knowledge-derived batches/contrasts $D_E$ **in the same optimization loop** (analogous to `Cycle-0` stem-only silence co-fed at every step).
2. **Assay-Factored Heads — Never Fake $Y_{\text{cell}}$:** Do not feed $E$'s predictions onto the cellular expression/activity head. Either:
   - **(A) Multi-Assay Joint Supervision (`D_vitro` + `D_cell`):** Train one shared physical/motif stem jointly on cellular data $D_{\text{cell}}$ and actual/simulated in vitro assay data $D_{\text{vitro}}$ (ProBound $-\Delta\Delta G$, SELEX, CAP-SELEX, PDB contact/folding energies) through **separate thin assay heads** (e.g., cell-specific $\mu_m(c)$ over shared cell-invariant binding energies—preventing `adapter-v3` Wall 1 bilinear sign flips by construction).
   - **(B) Stem-Level Interventional / Contrastive $E \to D$:** Where $E$ cannot predict absolute cellular levels, translate $E$ into **local relative contrasts and invariances** on the shared stem—1-bp/2-bp mutational slopes $\Delta E_{\text{stem}}(x \to x_{\text{mut}}) \approx \Delta\Delta G_E$, 3D steric-clash exclusions, and null-flank invariances (`Cycle-0`).
3. **Confidence-Weighted & Self-Tempered Mixing ($\lambda_E$ Controlled by Validation NLL):** Weight each synthetic/contrastive example by $E$'s own statistical certainty (e.g., motif IC, ProBound support, buried contact distance), and learn/anneal the mixing weight $\lambda_E$ strictly on held-out validation NLL so $D_{\text{cell}}$ smoothly overrides $E$ whenever real data is abundant and contradicts in vitro assumptions.
4. **Targeted to $D$'s Blind Spots (Closed-Loop with ASA):** Do not flood SGD with synthetic examples of abundant IID patterns that $D_{\text{cell}}$ already nails. Use epistemic disagreement (`|f_BB1 - f_BB2|`), rare-mechanism audits, and 1-bp clutter diagnostics to concentrate $D_E$ on regimes where observational $D_{\text{cell}}$ is information-starved (rare TFs, 1-bp SNV VEP, neutral flanks, unseen double/triple mutants, unseen cell types).
5. **Head-to-Head Continuous Control ($\Lambda_\phi(E)$):** Always benchmark $E \to D$ co-feeding against **continuous Empirical-Bayes prior precision** $\Lambda_\phi(E)$ (e.g., smooth 3D distance prior variance $\sigma^2_{ij} = \sigma_0^2 + \sigma_{\text{3D}}^2 e^{-d_{ij}/\ell}$ jointly refit with main effects) so we learn empirically when data-space feeding beats parameter-space prior geometry—and when it does not.

---

## 4. Locked Scoreboard, Mandatory Controls & Falsifiers

All evaluations must enforce zero leakage (canonical-RC splits, homology/mutational-order holdouts, uniform reservoir sampling, GAME Native == Local HTTP `0.00e+00` where applicable) and report **3 seeds** on every promoted claim.

### Mandatory Null & Bitter-Lesson Controls (Every Track)
- **Pure-$D$ baseline:** Same architecture (`E_law` only, no $E_{\text{data}}$) trained on $D$ alone.
- **Bolted-graph EKI baseline:** Current `flagship` / `adapter-v3` side-channel injection.
- **Sequential-feeding negative control:** Pretrain on $D_E$ $\to$ fine-tune on $D$ (explicitly measures catastrophic forgetting vs. co-feeding).
- **Corrupted / Shuffled-$E$ null falsifier:** Randomly permute $E$ (column-shuffled PWMs, permuted PDB residue indices). A valid method must suffer **`< 0.005` drop in $r$ / $R^2$** relative to pure-$D$ (Lean 4 Soft-Prior Law).
- **Data-scaling curve ($N$-sweep):** Verify that gains do not turn negative ("Bitter-Lesson inversion") as $N_{\text{real}}$ grows.

### Benchmark Ladder
1. **Track 1 — Synthetic Known-Truth & Corrupted-Prior Stress Test** (`meta-self-abstractor` M2 + `feature-injection-overhead` Law 1–3):
   - 10 supplied PWMs (6 accurate, 2 corrupted exceptions, 2 null decoys) + 6 hidden rare motifs.
   - Must match or beat `A8_FQW_Routed_SAN` (`R² = 0.9514`, `SNV r = 0.914`, `rare_rec = 1.00`, `exc_rec = 1.00`) while passing the shuffled-prior null and showing zero catastrophic forgetting on rare motifs.
2. **Track 2 — Cold Protein DMS Epistasis & Cross-Domain Shift** (cracking the current discrete-EKI rejection walls):
   - **GB1 (`SPG1_STRSG_Olson_2014`, `2QMT.pdb`):** Beat both 1-round FQW (`R² = 0.8918`, where discrete cycle-EKI accepted 0 terms) and the pure Delta-CNN (`R² = 0.9194, r = 0.9592`), with `< 0.005 r` loss under permuted `2QMT` distances.
   - **Domainome `PF00046` (6 unseen human homeodomains):** Close the `12.2%` domain-shift gap between `A8` (`R² = 0.548`) and the replicate Bayes ceiling (`R² = 0.664`) using co-fed 3D packing / MSA evolutionary contrasts or Empirical-Bayes $\Lambda_\phi(E)$.
3. **Track 3 — Real Human Regulatory DNA (`K562 + HepG2` lentiMPRA + `CAGI5 15,341` SNVs + `WTC11` Few-Shot):**
   - Compare `HumanLegNet + E_law` co-fed with 160-TF `TFin3D`/ProBound `D_vitro` & stem-level 1-bp $\Delta\Delta G$ contrasts directly against `flagship` `3× StatMech160TF` and `3× PureLegNet` on:
     - Bulk IID `K562` / `HepG2` `R²` (`0.6479` / `0.6207` target),
     - Differential `Δ(K562 − HepG2)` (`R² = 0.4564, r = 0.6790` target, verifying canonical TF polarity such as `HNF4A` in HepG2 vs `GATA1/TAL1` in K562),
     - Zero-shot `CAGI5` `15,341` SNVs (`r = 0.4631` target, `Δr > +0.026` over pure LegNet),
     - Few-shot `WTC11` (`N = 100, 250`: `R² > 0.495 / 0.515`).

---

## 5. Smallest Discriminating Experiments (Run First)

1. **Fastest Protein Test (Minutes, CPU/GPU) — Co-Fed Contrastive $D_E$ vs. Empirical-Bayes $\Lambda_\phi(E)$ on Cold GB1:**
   - Compare four arms on `SPG1_STRSG_Olson_2014` (`2QMT.pdb`):
     - `(a)` Pure Delta-CNN + Pure Boltzmann baseline (`D` only),
     - `(b)` Sequential pretrain on `2QMT`-derived contact/energy synthetic pairs $\to$ fine-tune on `D` (catastrophic-forgetting control),
     - `(c)` **Co-fed ("medicine with the food")** multi-task / contrastive `2QMT` supervision annealed by validation NLL,
     - `(d)` **Joint Empirical-Bayes $\Lambda_\phi(E)$** with $\sigma^2_{ij} = \sigma_0^2 + \sigma_{\text{3D}}^2 e^{-d_{ij}/\ell}$ tuned on `val`,
     plus permuted-PDB null controls for `(c)` and `(d)`.
2. **DNA Stem-Contrast Test — Generalizing `Cycle-0` from Nulls to Positive 1-bp $\Delta\Delta G$:**
   - On `K562 + HepG2` lentiMPRA (`124.8k` canonical-RC cores), take `HumanLegNet + ThermodynamicStericLayer` (*without* frozen 160-TF side-channels) and co-feed stem-only `Cycle-0` nulls + high-IC 1-bp ProBound $\Delta\Delta G$ contrastive pairs in every batch. Evaluate bulk `R²`, `Δ(K562 − HepG2)`, and `CAGI5 15,341` SNVs against `flagship` `3× StatMech160TF` and sequential pretraining.

---

## 6. Kill / Pivot Criteria

- **Kill naive synthetic-label mixing immediately** if co-fed $D_E$ degrades bulk IID calibration (`> 0.005 R²`) or fails the shuffled-prior null test (`> 0.005 r` drop).
- **Pivot to Empirical-Bayes $\Lambda_\phi(E)$** if parameter-space prior covariance consistently beats data-space co-feeding at matched compute on Tracks 1–2.
- **Pivot back to bolted-graph $E_{\text{data}}$ + `ModDrop`** on Track 3 if co-fed `D_vitro` / stem-level contrastive `E → D` fails to match or exceed `flagship` `3× StatMech160TF` on `CAGI5` SNVs (`r = 0.4631`) and `Δ(K562 − HepG2)` (`r = 0.6790`) at matched 3-seed controls.
- If any promising variant stalls on an optimization or engineering wall rather than falsification, log **Goal / Where I stopped / Clues / Likely unlock / Smallest discriminating experiment** in `OPEN_WALLS.md` per [AGENTS.md](../AGENTS.md).
