# Analysis scripts

Each script reads committed files in `results/` (paths are relative to the repository) and prints the
numbers reported in the commit messages of the `grokking-testbed` branch. None of them trains anything,
except `convex_shared_head.py`, which recomputes its baseline from scratch.

| Script | Reads | Reports |
|---|---|---|
| `cnn_paired_stats.py` | `*conv*.tsv`, `downstream_*`, `persistent_*` | paired seed differences and 95% CIs for the CNN experiments |
| `convex_shared_head.py` | (data regenerated as in `wake_sleep_shared_head.py`) | convex nuclear-norm + l1 baseline; `python analysis/convex_shared_head.py results/convex_shared_head.tsv` |
| `analyze_grok.py` | `grokking_wake_sleep.tsv` | sleep vs weight decay vs norm-matched shrink (30-50% data) |
| `analyze_memo.py`, `analyze_memo2.py` | `grokking_memoriser*.tsv` | Hasse memoriser: clean, exception, label-noise conditions |
| `analyze_baselines.py` | `grokking_baselines_*.tsv` + earlier files | nuclear-norm decay and Grokfast comparison |
| `analyze_confirm.py` | `grokking_baselines_clean30*.tsv`, `grokking_wake_sleep.tsv` | 20-seed check, 30% data |
| `analyze_transfer.py` | `grokking_transfer_*.tsv` | reuse of the addition embedding for subtraction / multiplication |
| `analyze_atoms.py` | `wormhole_atoms.tsv` | rank-one atom learner over sets, phases, reals |
| `analyze_msleep.py` | `grokking_msleep_*.tsv`, `grokking_baselines_clean{10,20,30}*.tsv` | description-length Fourier sleep vs baselines |
| `analyze_dsleep.py` | `grokking_dsleep_*.tsv`, `grokking_mul*_baselines.tsv` | sleep with discovered symmetry (multiplication, addition) |
| `analyze_signals.py` | `symmetry_sleep_signals_*.tsv` | scrambled-sensor signals: discovered cyclic order, pooled rewrite, forgetting ablation, acceptance gates |
| `analyze_climb.py` | `grokking_climb_clean30_s5to9*.tsv` | climbing out of the memorising solution (inverted objective, SAM) and the rim distance as a signal |
| `analyze_attention_bottleneck.py` | `attention_bottleneck.tsv` | bottlenecked attention to memory with input-inferred contexts; pure-noise memorisation control |
| `analyze_integrated_benchmark.py` | `integrated_benchmark*.tsv` | staged abstraction from frequent contexts vs joint low-rank, local, attention, MLP on rare contexts |
| `analyze_feature_umap.py` | `feature_umap_lfc*.tsv` | features-first UMAP-style maps on simulated counts: rare type, nuisance cycle, module tethering |
| `plot_sequence_feature_map.py` | `sequence_feature_map_*` | 7-mer enrichment (active vs shuffled) with confirmation; sequence maps |
| `plot_huddinge_kmer_map.py`, `plot_huddinge_trees.py` | `huddinge_kmer_map*` | Huddinge-distance layout of 7-mers and climbing-tree motif families coloured by enrichment |
| `plot_sequence_read_clusters.py` | `sequence_read_clusters*` | reads clustered by Huddinge motif families (presence, evidence weight, position): maps, combinations, positions, barcodes |
| `plot_sahu_spacing_grammar.py` | `sahu_spacing_*` | spacing and orientation grammar between motif families in the Sahu promoters, with sensitivity bound |
| `plot_catalogue_bridge.py` | `catalogue_bridge_*` | when a feature catalogue beats testing every candidate: catalogues from separate pairs, from the same data, and label-free |
