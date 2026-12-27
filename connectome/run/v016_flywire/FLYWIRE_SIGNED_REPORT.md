# Adult *Drosophila* FlyWire v783 Signed-Neurotransmitter Motif Discovery (`autoseed_graph` v0.1.6)

**Date:** 2026-12-27  
**Data:** Official FlyWire FAFB v783 whole-brain connectome — `Supplemental_file1_neuron_annotations.tsv` (139,248 neurons; Schlegel et al. 2024 *Nature*, including `top_nt` neurotransmitter predictions from Eckstein et al. 2024 *Cell* and `ito_lee_hemilineage` developmental lineages) + `proofread_connections_783.feather` (16.8M neuropil-resolved connections; Dorkenwald et al. 2024 *Nature*, Zenodo `10676866`).  
**Engine & Null Model:** `autoseed_graph` v0.1.6 (`e5091bd`) — Dale's-law signed node labels `cell_class:NT` (`ACh` excitatory, `GABA` inhibitory, `Glu` inhibitory/GluCl, `DA` / `Mod` modulatory), **strict `(src_signed_label, src_side, dst_signed_label, dst_side)` hemisphere + Dale's-law + reciprocal-dyad-preserving null** (`n_null = 99`, `support = "mni"`, `shoulders = True`, `vertical_shard = True`, `alpha = 0.05`, `min_count = 5`), followed by **developmental hemilineage (`ito_lee_hemilineage`) + hemisphere + Dale's-law reciprocal null stress tests** (up to 196 hemilineages).

---

## 1. Signed `k = 2` Reciprocity Hierarchy Across the Adult Brain

Even after preserving per-node degrees, hemisphere, and Dale's-law cell-type pairs, strong reciprocal connections (`>= 50` synapses, 12,548 adult central-brain neurons, 41,320 edges) are overwhelmingly **fast E–I and cross-inhibitory feedback**, while neuromodulatory pairs show ~1.0× (zero excess reciprocity):

| System | Total `k = 2` Recip | Strongest Signed Reciprocal Pairs (`obs / exp`, fold) |
|---|---|---|
| **Whole Central Brain (`>= 50`, 12,548 N, 41.3k E)** | `1,625 / 584.8` (**2.78×**, `z = 78.3`) | **`ACh⇄Glu`: `7.88×`** (`264/33.5`), **`ACh⇄GABA`: `4.95×`** (`549/111.0`), **`GABA⇄Glu`: `4.66×`** (`109/23.4`), `GABA⇄GABA`: `3.16×`, `ACh⇄ACh`: `3.02×`; vs. `ACh⇄DA`: `1.05×`, `GABA⇄Mod`: `1.03×`, `DA⇄Mod`: `1.00×` |
| **Central Complex (`>= 20`, 2,120 N, 12.6k E)** | `1,510 / 348.6` (**4.33×**, `z = 89.3`) | **`GABA⇄GABA`: `7.46×`** (`622/83.4`), **`Glu⇄Glu`: `6.54×`** (`57/8.7`), `ACh⇄ACh`: `4.87×`, `ACh⇄Glu`: `4.00×`, `ACh⇄GABA`: `2.45×` |
| **Olf + LH + MB + DN (`>= 15`, 4,136 N, 28.5k E)** | `4,135 / 2,993` (**1.38×**, `z = 51.8`) | **`ACh⇄Glu`: `3.06×`** (`249/81.4`), `ACh⇄GABA`: `1.73×`, `ACh⇄ACh`: `1.50×`, `ACh⇄DA`: `1.09×` |

---

## 2. Headline Shadow-Free Signed Microcircuits & Developmental Hemilineage Stress Test

### A. 12,548-Neuron Adult Whole Central Brain (`>= 50` synapses, `97.1 s`, 72 motifs across `k = 3..5`)
1. **#1 `k = 3` peak — Incoherent GABAergic Disinhibition / Gain-Control FFL (`obs = 207 / 40.36`, `5.1×`, `91` exact L==R homologous `cell_type` triples; survives 196-hemilineage null: `207 vs 65.86`, `3.1×`, `p = 0.02`):**
   - `Cent:GABA -| Cent:ACh -> Cent:ACh` AND `Cent:GABA -| Cent:ACh` (`B->A (+), C->A (-), C->B (-)` — e.g. `CB0559`, `CB0902`, `SMP545`).
2. **`k = 3` shoulder — Ascending-Sensory Negative Feedback Loop (`obs = 12 / 3.35`, `L = 23, R = 21, X = 2`, `12` exact L==R homologous triples; survives 196-hemilineage null: `12 vs 5.20`, `p = 0.02`):**
   - `AN:ACh -> Cent:ACh -> Cent:GABA -| AN:ACh` (e.g. `AN_multi_95 -> AVLP209 -> SAD082 -| AN_multi_95`).
3. **`k = 4–5` E–I & Dual-Inhibition (`GABA + Glu`) Bi-Fans (`z_v = 13–22`):**
   - `{2 Cent:ACh} -> {Cent:ACh, Cent:GABA}` (`obs = 233 / 59.44`, `z_v = 21.85`, **115 exact L==R homologous cell-type quads**).
   - `{2 Cent:GABA} -| (Cent:ACh -> Cent:ACh)` (`obs = 66 / 1.95`, **34×**, `z_v = 16.89`, `d_min = 2`, 5 edges).
   - `{Cent:ACh, Cent:Glu} -> {Cent:ACh, Cent:GABA}` push-pull E/I shoulder (`126 / 39.29`, `z_v = 13.06`, 54 homologous quads).
   - `Cent:Glu -| {2 Cent:ACh} -> {Cent:ACh, Cent:GABA}` 3-layer glutamatergic gate shoulder (`43 / 0.84`, **51×**, `z_v = 19.01`, `ATL012/CRE011/CRE022/LAL112`).

### B. Adult Olfactory + LH + MB + Descending (`4,136` N, `28.5k` E, `>= 15` syn, `71.6 s`, 30 motifs across `k = 3..6`)
**All 7 / 7 tested headline motifs survive all 68 developmental hemilineages + hemisphere + Dale's-law reciprocity at `p = 0.02`:**
- **Adult conservation of larval `sensory -> PN -> LHN` — now neurotransmitter-resolved:**
  - `ORN_DL1 (ACh) -> {DL1_adPN ⇄ DL1_adPN (ACh)} -> {2 LHLN:GABA + 1 LHLN:Glu}` (`k = 6` peak, `obs = 11 / 0.00`, `z_v = 8.08`, 10 edges, `L = 183, R = 453`; `k = 5` sub-circuit survives 68-hemilineage null **18×**, `11 vs 0.61, p = 0.02`).
  - `ALPN:ACh (DM2_lPN) -> {2 ALLN:GABA (lLN2P_b) ⇄ 2 ALLN:Mod (lLN2T_c)}` 12-edge antennal-lobe normalization clique (`k = 5` peak, `13 / 0.35`, survives 68-hemilineage null **16×**, `13 vs 0.82, p = 0.02`).
- **Signed descending-neuron steering hierarchy (`DNa02`, `DNa13`, `DNae005/007`, `DNde003`, `DNg88`):**
  - Cholinergic `DN:ACh` FFL cascade (`k = 3..5`, `14 / 0.13`, `7.4×` vs. 68-hemilineage null, `p = 0.02`) flanked by **GABAergic & glutamatergic inhibitory DN shoulders** at `k = 4` (`{3 DN:ACh} + DN:GABA`, `16 / 1.64`, `13` exact L==R cell-type homologs, `p = 0.02` vs. 68 hemilineages) and `k = 6` cross-hemisphere `{2 DN:ACh} -> {2 DN:Glu} -| DN:ACh` (`11 / 0.02`, `550×`, `X = 62`).

### C. Adult Central Complex (`2,120` N, `12.6k` E, `>= 20` syn, `17.4 s` `step = 1`, `248 s` `step = 2`)
Blindly recovers the fly's compass and vector-navigation architecture — and the **31-hemilineage null cleanly separates developmental-lineage wiring from sub-lineage synaptic clustering**:
- **Explained by developmental hemilineage (`p = 0.24–1.00`):** `EPG / PEN_a / PEN_b -> EL` columnar compass projections (lineage-wired by neuroblast!).
- **Survives 31-hemilineage + hemisphere + Dale's-law reciprocal null (`p = 0.02`):**
  - **`{hDeltaA:ACh ⇄ hDeltaA:ACh ⇄ FB4Z:Glu}`** 6-edge mutual E–I triad (`obs = 23` vs `8.96`, `2.6×`, `p = 0.02`), growing via `max_step = 2` into a **14-edge `{3 hDeltaH:ACh} ⇄ {2 FB5R/U:Glu}`** fan-shaped body navigation peak (`16 / 0.27`, `59×`, `z_v = 7.25`).
  - **`{4..6 ER4d:GABA}`** mutual ring-neuron clique (`k = 4`: `74 vs 0.18`, **411×**, `p = 0.02`; grows to `k = 6`, `d_min = 5`, 27 edges) and **`{3..5 ER4m:GABA} -| EPG:ACh`** (`k = 4` shoulder: `24 vs 0.20`, **120×**, `p = 0.02`).
- **3-neurotransmitter compass-to-steering circuit (`max_step = 2` only, `k = 5` peak, `9 / 0.25`, `36×`, `z_v = 6.23`):**
  `{ER4m ⇄ ER4m (GABA)} -| EPG (ACh) -> PFL2 (ACh)` gated by `Delta7 (Glu) -| PFL2 (ACh)` — combining visual-landmark GABA ring neurons, cholinergic compass readout, and glutamatergic bump shaping onto `PFL2` steering output.
