# R008 completed: PBMC paired modality benchmark

[Precommitted protocol](PROTOCOL.md), [RNA outputs](rna), [ATAC outputs](atac), [workflow](https://github.com/jutaipal/self-abstracting-networks/actions/runs/50041214760) (success). Both modes completed with independent feature discovery and label-blind UMAP.

| Method | RNA macro AP | RNA rare AP | ATAC macro AP | ATAC rare AP |
|---|---:|---:|---:|---:|
| Standard PCA/LSI + UMAP | .844632 | .738798 | .729419 | .576558 |
| Confirmed core UMAP | .579389 | .396190 | .191591 | .057288 |
| Aggregate expansion UMAP | .548044 | .351504 | .235226 | .102587 |
| Single-anchor expansion UMAP | .548832 | .327470 | .234876 | .098705 |
| Balanced aggregate UMAP | .526353 | .349430 | .230268 | .102655 |
| Selected binary variables PCA/UMAP | .789779 | .679347 | .368905 | .190032 |
| Hybrid UMAP | .723694 | .549266 | .589191 | .391800 |

RNA 115 confirmed core groups; ATAC 42. The first biological test is a negative result for replacing conventional representations with binary co-occurrence module scores. ATAC benefits from expansion relative to its weak cores, but aggregate and single-anchor results are nearly identical and far below LSI. RNA expansion worsens retrieval vs cores. Hybrid partly rescues performance, still below baseline. No evidence of superior rare-type sensitivity in these data. Single donor, RNA-derived transferred cell labels, coarse depth adjustment, top prevalent ATAC candidate filtering, lossy binary counts and mean scores, possible redundant expanded modules. This comparison concerns transferred type retrieval, not detection of every real biological programme. More promising next steps are conditional count/peak models, supported motif-based features and independent donor/replicate tests. All individual metrics, membership tests and visualizations retained. No claims of causal or unique feature identities.
