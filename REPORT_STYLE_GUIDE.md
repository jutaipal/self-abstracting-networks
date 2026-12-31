# SAN Scientific Reporting Style Guide (Dual-Audience Standard)

Self-Abstracting Networks (SAN) serves two fundamentally different readers: **human scientists** (who absorb structure fastest through clean visuals, spacious pacing, and domain-native narratives) and **autonomous AI agents / technical reviewers** (who need exhaustive, unambiguous, machine-scannable contracts, unrounded tables, failure registries, and exact reproduction commands).

Every major SAN research milestone or real-world study SHOULD therefore produce **two paired reports** backed by the same immutable JSON results and git commits:

1. **Human Research Brief (`.pdf`, 3–4 pages)** — *Nature* / *Science* Research Brief style, targeted to domain specialists in the study's field while remaining completely accessible to any general scientific reader.
2. **Agent & Technical Verification Dossier (`.md` + `.json`)** — Dense, structured, machine-scannable specification for successor agents, automated verifiers, and engineering/scientific reviewers.

---

## Part 1 — Human Research Brief (3–4 Page *Nature* / *Science* Style PDF)

**Canonical visual reference:** `adversarial_self_abstractor/protein_dms/Protein_DMS_Self_Abstraction_Report.pdf` (*"Teaching AI to Empty Itself Into Protein Physics"*) and `SAN_Protein_Stability_Report.pdf`.

### 1.1 Audience Calibration (Specialist Precision + General-Reader Clarity)
Write simultaneously on **two layers** — just like a *Nature* Research Briefing or *Science* Report:

- **Primary specialist layer:** Address the actual scientists in the target discipline using their native physical quantities, experimental assays, standard benchmarks, and failure modes.
  - *Protein biophysics / DMS:* folding & binding free energies ($\Delta G$, $\Delta\Delta G$ in kcal/mol), buried core vs. solvent-exposed surface, desolvation penalties, HSE-up / C$\beta$ contact density, crystal/AlphaFold structural confidence (pLDDT), replicate noise ceilings, homology/cluster leakage, Rocklin/Lehner assays, ThermoMPNN / PLM baselines.
  - *Regulatory genomics / VEP:* sequence logos, PWM/motif syntax, spacing/orientation grammar, tissue-specific expression, MPRA/STARR-seq assays, variant effect calibration, linkage/sequence-homology splits.
  - *Statistical physics / ML systems:* effective dimensionality, phase transitions, compression bits (MDL/Kraft), prequential log-loss, catastrophic tails, OOD shift walls, compute/parameter parity.
- **General scientific reader layer:** Any physicist, biologist, or computer scientist opening Page 1 should grasp **the problem, the 3-step mechanism, the headline result, and the honest limitation in under 90 seconds** without needing to decode internal repo acronyms (avoid dumping raw internal flags like `kraft_warp_margin_bits` or `val_screen_idx` into the main narrative — place exact statistical/code mechanisms cleanly inside `"FOR SPECIALISTS"` boxes!).

### 1.2 Page Budget, Whitespace & Visual Grammar (STRICTLY ENFORCED)
Dense walls of `7.5 pt` text and dark corporate banners defeat human reading. Follow this exact airy layout grammar:

| Element | Specification | Anti-Pattern to Avoid |
|---|---|---|
| **Page count** | **3 or 4 pages** (never spill a stray box onto page 5) | Cramped 4-page wall of tiny text or awkward 1-box overflow |
| **Margins** | Generous: **`0.72–0.80 in`** left/right, **`0.62–0.70 in`** top/bottom | Narrow `<0.55 in` margins |
| **Page 1 Masthead** | **Clean white background**: small uppercase teal kicker (`8 pt`, bold, tracked), large dark charcoal title (`19–21 pt`, bold), concise 2-sentence slate subtitle (`10 pt`, leading `14 pt`) | Heavy dark-navy banner box eating vertical space |
| **KPI Strip (Page 1)** | **3-column** soft cool-gray bar (`#F4F7FA`, thin `#DCE3EA` dividers), large bold teal/navy headline metric (`16–18 pt`), 2 short plain-English sublines (`8–8.5 pt`) | 4+ cramped boxes or dense multi-line KPI cells |
| **Body Typography** | Clean sans-serif (`Helvetica` / `DejaVu Sans`), **`9.2–10.0 pt`** body text with airy **`13.0–14.2 pt`** leading; short 2–4 line paragraphs; numbered 1–2–3 plain-English mechanism steps on Page 1 | Sub-8pt prose or long 10-line dense blocks |
| **Figures (Highest Bandwidth)** | **2 airy panels per figure** (max 3 only if un-crowded); **bold lowercase `a`, `b`** labels top-left; thin left/bottom axes (`0.8 pt`), light horizontal gridlines, colorblind-safe *Nature* / Okabe–Ito palette, direct bar/point labels, 300 DPI | Cluttered 3-panel tiny-font charts, colliding labels, redundant legends |
| **Tables** | Compact (5–8 rows max on human pages!), dark slate header (`#1E293B`), subtle horizontal rules (`#E2E8F0`), bold tinted highlight row, generous cell padding (`4–5 pt`) | Exhaustive 15-row, 11-column spreadsheets (put full tables in the Agent Report!) |
| **For Specialists Box** | Soft ice-blue box (`#EEF6FA`) with crisp left teal accent bar (`3 pt`, `#0E7C7B`), uppercase teal title (`FOR SPECIALISTS — ...`), `8.3–8.8 pt` dense technical bullet points (leakage audit, statistical gate, CV details) | Mixing heavy internal formulas into the plain-English lead |
| **Verdict Table (Page 3)** | 3 columns: `Component / Test`, `Verdict` (`Clean win`, `Major win`, `Honest boundary`, `Negative result`), `What Happened on Real Data` | Hiding negative results in footnotes |
| **Page 4 Structure** | 1. **Open Boundaries & Future Directions** (3–4 crisp bullets covering: *(a)* highest-value existing datasets to ingest first, *(b)* highest-marginal-utility new experiments or measurements grounded in residual/oblique structure, *(c)* low-probability high-impact exploratory probes / over-the-horizon ideas, and *(d)* unresolved modeling or theoretical walls); 2. **Credit to Prior Science (Collegial Attribution)**; 3. **Relevant User Prompts** (light gray italic box); 4. Thin rule + **2-column Signature & SHA-256 Data Provenance** footer | Skipping negative boundaries, omitting concrete future experimental/modeling directions, claiming novelty, or omitting verbatim prompts |

### 1.3 Scientific Integrity & Mandatory Visual QA
- **Zero novelty or breakthrough claims:** Never self-declare a "breakthrough", "paradigm shift", or "state-of-the-art". Report exact gaps against strong published predictors prominently on Page 1 and in Figure 1.
- **Unicode hygiene:** Avoid combining accent glyphs (e.g., `σ̂`, `Ĝ`) in built-in PDF fonts where they render as missing-glyph squares (`■`); use clean Unicode or registered TrueType fonts and inspect every glyph visually.
- **Mandatory page-by-page inspection:** Render and inspect **every figure PNG** and **every page of the compiled PDF** before committing. Fix every overlap, orphan line, or spacing defect.

---

## Part 2 — Agent & Technical Verification Report (`.md` + `.json`)

**Audience:** Successor AI agents, automated verifiers, independent code reviewers, and benchmark harnesses.

While the Human Brief optimizes for visual clarity and 3-minute comprehension, the **Agent Report** optimizes for **zero ambiguity, zero silent omissions, and single-pass machine parsing**:

1. **Structured Provenance Header (YAML/Markdown table):** Exact repository, branch, commit SHAs, dataset SHA-256 prefixes, split counts, hardware, seeds, wall-clock runtime, paid API cost (`$0.00`), and test-suite pass count.
2. **Code & API Contract Deltas:** Exact files modified, new public parameters/primitives, backward-compatibility invariants, and unit tests added.
3. **Leakage, Null-Control & Security Assertions:** Explicit pass/fail table of every scientific integrity check (permutation drift, cluster disjointness, verified max global sequence identity, pure-null FWER, code-injection blocking, rollback monotonicity).
4. **Complete Unabridged Scoreboards:** Every model, baseline, ablation, published comparator, per-fold CV row, uncertainty metric (`cov90`, NLL bits, error–$\sigma$ $\rho$), catastrophic error resistance (`cat_resistance`, worst-group resistance, mean severity, `q99`, `cat_detection_auroc`), **overfitting/memorization & effect-fidelity diagnostics** (`effect_std_ratio`, `response_slope`, `tail_suppression_ratio`, asymmetric sign-inversion rates, `group_bias_rmse`, `familiarity_mae_gap`), burial/regime strata, parameter counts, and wall-clock train/inference timings.
5. **Exact Discovered-Law Serialization:** Full list of accepted features/rules (`feature_id`, `kind`, `indices`, human-readable expression, exact weight, origin, MDL struct bits) plus adversarial critic (`r_BB`) whitening variance before vs. after.
6. **Structured Negative-Result & Open-Wall Registry (per `AGENTS.md`):** Explicitly tag each negative finding or limitation as `DISPROVEN` vs. `DEFERRED (CRUTCH / REPRESENTATION CEILING)` with **Stage of Loss**, **Evidence**, **Replacement Trigger**, and **Likely Unlock** so stronger future models skip true dead ends and immediately target high-leverage unlocks.
7. **Future Directions & Experimental Acquisition Roadmap (MANDATORY):** Every report MUST end with an explicit, falsifiable **Future Directions** section separated cleanly into:
   - **Existing data & representation directions:** Which existing public datasets or oblique auxiliary sources should be ingested/tested next (explicitly tagging each utility estimate as `assumed`, `estimated_cross_fitted`, or `experimentally_demonstrated`).
   - **Experimental / active-acquisition directions:** Highest-marginal-utility new measurements or deconfounding experiments (both budget-constrained and unconstrained where applicable), explicitly flagging collinear repeats to avoid and specifying the downstream target objective.
   - **High-upside / over-the-horizon exploratory probes:** Uncertain or lower-probability directions of high importance (e.g., Weitzman reservation-price candidates or barrier-crossing warp/representation jumps) together with the cheap probe cost and independent confirmation gate required before adoption.
   - **Unresolved modeling, algorithmic, and theoretical directions:** Concrete next steps and kill/pivot criteria for successor researchers and future models.
8. **Exact Reproduction Commands:** Copy-pasteable shell commands to re-run tests, audits, GPU benchmarks, figure generation, and PDF compilation deterministically (including exact `HASA_VERSION` / `SAN_CONTRACT_VERSION` stamps).
