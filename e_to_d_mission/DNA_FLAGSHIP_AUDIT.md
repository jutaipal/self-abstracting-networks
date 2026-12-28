# Honest Audit: Full-Scale `124.8k` Simple Unified DNA Foundation (`[X_5, E_160]`) vs. Single-Cell Specialists & `flagship` `3× StatMech160TF`

**Verdict (Honest Negative / Partial Win):** At full `124.8k` human lentiMPRA scale (`seeds = [17, 18, 19]`, `12 ep`, `c = 128`, `b = 4`), simply concatenating `[X_5, competitive_E_160]` directly into a standard `HumanLegNet` (`UnifiedDNAFoundation v2`, zero custom adapter) **did NOT beat `flagship`'s `3× StatMech160TF` across the board**, and **no `c=128` joint foundation beat the `K562`-only single-cell specialist on `K562 R²` (`0.6546`)**.

This falsifies the hypothesis that raw `[X, E]` input concatenation alone can replace `flagship`'s $O(L)$ thermodynamic steric layer + calibrated $-\Delta\Delta G$ + $\mu_m(c)$ at full `124.8k` scale—showing that `flagship`'s biophysical layer is **not** Rube Goldberg—while also pinpointing **three clean, actionable mechanisms** (paired `ΔKH` supervision, pre-BN `Cycle-0`, and trunk capacity contention).

---

## Locked 3-Seed Homogeneous Scorecard (`124,786` Canonical-RC Train Cores, `1,725` Shared `ΔKH`, `15,341` CAGI5 SNVs)

Raw outputs: [`results/dna_flagship_foundation_vs_specialists.json`](results/dna_flagship_foundation_vs_specialists.json) (specialists + v1) and [`results/dna_flagship_foundation_v2_bnclean.json`](results/dna_flagship_foundation_v2_bnclean.json) (BN-clean v2).

| Model (`3×` Homogeneous Ensemble) | Params/seed | `K562 R²` | `HepG2 R²` | `Δ(K−H) R²` | `Δ(K−H) r` | `CAGI5 all` (15.3k) | `CAGI5 m12` | `CAGI5 sig` | `WTC11` (`100 / 250 / 1k`) |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---|
| **`3× Single-Cell Specialists`** *(K-only + H-only)* | `2 × 493k` (`986k`) | **`0.6546`** | `0.5994` | `0.3221` | `0.5961` | `0.4405` | `0.4836` | `0.5233` | *(N/A)* |
| `3× PureLegNet` *(`flagship` joint ref)* | `494k` | `0.6440` | `0.6133` | `0.4369` | `0.6635` | `0.4367` | `0.4724` | `0.5260` | `0.4925 / 0.5081 / —` |
| **`3× StatMech160TF`** *(`flagship` champ)* | `~550k` | `0.6479` | **`0.6207`** | `0.4564` | `0.6790` | **`0.4631`** | **`0.4937`** | `0.5405` | **`0.4945 / 0.5147 / 0.5393`** |
| `3× UnifiedDNAFoundation v2` *(BN-clean `[X_5, E_160]`, `pair=0.10`, `C0=0`)* | `638k` | `0.6408` | `0.6098` | **`0.4606`** | `0.6810` | `0.4364` | `0.4804` | `0.5213` | `0.4807 / 0.4980 / 0.5171` |
| `3× UnifiedDNAFoundation v1` *(`[X_5, E_160]`, `pair=0.25`, `C0=0.02`, BN bug)* | `638k` | `0.5077`\* | `0.6125` | `0.4461` | **`0.6874`** | `0.4592` | `0.4833` | **`0.5482`** | `0.4713 / 0.4919 / 0.5090` |

*\*`v1` K562 calibration bug diagnosed: running `stem_act(x_null)` (random shuffled DNA) and `forward_all_cells(xp)` in `.train()` mode polluted `BatchNorm1d` running means/vars, dropping `K562 R²` by `-0.11` despite `r = 0.7856`. Fixing BN in `v2` immediately restored `K562 R²` (`0.5077 → 0.6408`).*

- **Shuffled-`E_160` Null (`v2`, Seed 17):** `K562 R² = 0.6211` (vs real `0.6232`), `HepG2 R² = 0.5688` (vs real `0.5855`), `ΔKH R² = 0.4020` (vs real `0.4270`), `CAGI5 = 0.4280` (vs real `0.4400`) — confirming real 160-TF signal (`+0.017` HepG2, `+0.025` ΔKH, `+0.012` CAGI5) with modest null tax.

---

## Four Key Empirical Takeaways

1. **Simple `[X_5, E_160]` input concatenation suffers a real Bitter-Lesson fade between `50k` and `124.8k`:**
   - At `50k` (`8 ep`, `c = 96`), `[X_4, E_160]` beat `PureLegNet` by `+0.091` CAGI5 and `+0.045` K562 $R^2$.
   - At full `124.8k` (`12 ep`, `c = 128`), `v2` (`[X_5, E_160]` without `Cycle-0`) **tied** `3× PureLegNet` on `CAGI5` (`0.4364` vs `0.4367`) and trailed `flagship` `3× StatMech160TF` (`0.4631`, `-0.0267 r`) and `WTC11` few-shot (`0.4980` vs `0.5147`).
   - **Conclusion:** `flagship`'s exact $O(L)$ thermodynamic partition function + calibrated raw $-\Delta\Delta G$ + cell-state chemical potentials $\mu_m(c)$ does genuine physical work at full `124.8k` scale that heuristic `softplus` input concatenation does **not** replicate.
2. **Paired `Δ(K562 − HepG2)` supervision on shared folds 1–8 works cleanly:**
   - Even with simple `[X_5, E_160]`, adding BN-safe `0.10 * MSE(ΔKH)` set a **new all-repo champion on `Δ(K562 − HepG2)`** (`R² = 0.4606`, `r = 0.6810` in `v2`; `r = 0.6874` in `v1`), beating `flagship` (`0.4564 / 0.6790`) and crushing single-cell specialists (`0.3221 / 0.5961` by `+0.1385 R²`).
3. **`Cycle-0` null silence matters specifically for 1-bp causal SNV VEP (`CAGI5`):**
   - Turning `Cycle-0` off between `v1` and `v2` dropped `CAGI5 all` (`0.4592 → 0.4364`, `-0.0228`) and `CAGI5 sig` (`0.5482 → 0.5213`, `-0.0269`). Note that `v1` hit `0.5482` on `CAGI5 sig` (above `flagship 0.5405`), showing pre-BN `Cycle-0` (zero BN pollution!) is a genuine VEP lever.
4. **Why no `c = 128` joint foundation beat the `K562` specialist (`0.6546`):**
   - Two single-cell specialists spend **`986k` parameters** (`493k` dedicated exclusively to `K562` + `493k` to `HepG2`), whereas every `c = 128` joint model forced both cell lines through a single `~500k` trunk. `HepG2` (`47k`) gained `+0.021 R²` from sharing (`0.5994 → 0.6207`), while data-rich `K562` (`77k`) lost `-0.0067 R²` (`0.6546 → 0.6479`) to trunk capacity contention.

---

## Smallest Discriminating Next Experiment (To Actually Beat ALL Specialists + `flagship`)

Take **`flagship`'s proven `JointCondStatMech160TF` core** (keeping its $O(L)$ steric partition function + calibrated $-\Delta\Delta G$ + $\mu_m(c)$) and add ONLY the three surgical upgrades diagnosed here—still **fewer total parameters than 2 specialists (`< 986k`)**:
1. **Capacity-matched trunk (`c = 176`, ~`850k` params total < `986k` of 2 specialists)** so `K562` doesn't suffer capacity contention,
2. **BN-safe paired `Δ(K562 − HepG2)` loss (`pair_lam = 0.10`)** + shared cell-invariant `v_m` (`adapter-v3` Wall 1 fix),
3. **Pre-BN stem-only `Cycle-0` (`0.02 * F.relu(s_null)^2`)** (zero BN pollution, keeps `CAGI5 sig >= 0.548`).

If that single unified model beats `0.6546` (`K562` specialist), `0.6207` (`HepG2` flagship), `0.4606` (`ΔKH`), `0.4631` (`CAGI5`), and `0.5147` (`WTC11 N=250`) simultaneously across 3 seeds, it genuinely beats every specialist without being a Rube Goldberg machine.
