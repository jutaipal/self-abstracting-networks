# Active Thread Marker — Explicit-Solvent `Autoseed-Per|Mut` 3D Distillation (v2, 30 Folds)

**Status:** IN PROGRESS (started 2026-12-28 22:33 UTC)  
**Branch:** `adversarial-self-abstractor`  
**Scope / Owned Files (please do not edit while active):**
- `adversarial_self_abstractor/autoseed_md.py`
- `adversarial_self_abstractor/test_autoseed_md.py`
- `adversarial_self_abstractor/protein_dms/distill_autoseed_permut_3d_v2.py`
- `adversarial_self_abstractor/runs/protein_permut_3d_distillation_v2/`
- `adversarial_self_abstractor/PROMPTS.md` (append-only at end)

**Explicitly Untouched by This Thread (safe for sibling threads):**
- `adversarial_self_abstractor/discovery_engine/`
- `adversarial_self_abstractor/docs/`
- `adversarial_self_abstractor/RECURSIVE_DISCOVERY_DESIGN.md`
- `adversarial_self_abstractor/fqw_engine.py`, `proposer_router.py`, `posthoc_interpreter.py`, `unified_fqw_abstractor.py`
- All files in `/home/agy/.gemini/antigravity-cli/scratch/TFin3D/` (read-only access only)

**What This Run Does:**
1. Downloads ~30–35 diverse compact high-res X-ray monomer folds (strictly excluding `2QMT`/`1PGB`/`1FCC` GB1 and `2VWF` GRB2-SH3, `<30%` sequence identity).
2. Runs 100 ps explicit-solvent TIP3P-FB + AMBER14SB NPT CUDA MD per fold (~1,700–2,000 residue 3D boxes).
3. Distills **AA-centered** side-chain freezing $\Delta S_{\text{sc}} = S_{\text{sc}} - \bar{S}_{\text{sc}}(\text{AA})$, backbone `S_bb_knn`, and uncapped **Grubmüller `Autoseed-Per|Mut`** $SO(3)/C_{2v}$ water rotational ordering + 6D water–water MIST (`min_poisson_z=4.0`) into `PerMutVoxelDistillNetV2`.
4. Evaluates strictly zero-shot on two completely unseen folds (`2QMT` GB1 and `2VWF` GRB2-SH3) + GB1 unseen-position CV and 4,000 unseen doubles.

*(This marker will be removed upon completion and commit.)*
