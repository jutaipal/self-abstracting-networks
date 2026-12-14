# Self-abstracting networks — research snapshot v0.1.0

Goal: discover simpler reusable computational representations while preserving supported particular features, reducing sampling noise and improving real-world prediction. Search efficiency is secondary to representational complexity and generalisation.

## Current status (2026-12-15)

See [research progress and priorities](RESEARCH_PROGRESS.md) for a consolidated assessment, including grokking, contradiction subspaces, memory and new real-data CNN/MLP negative results. The historical snapshot and archive below are retained for provenance. This branch is exploratory; no general real-world predictive superiority is established.

## Contents
- `archive/`: earlier experimental Python scripts, Lean prototypes, raw TSV outputs and traces, preserved with their original filenames. Includes positive, negative, and incomplete pilot experiments. The earlier wake–sleep ZIP is retained and its scripts also extracted.
- `experiments/wake_sleep_shared_head.py`: latest multi-output low-rank-plus-sparse-residual wake–sleep experiment. Sleep uses cumulative sufficient statistics, not individual samples. Compares ridge, pruning, retrospective factorisation, random restarts and alternating optimisation. The feature map is fixed; this is not a full end-to-end self-abstracting network.
- `results/wake_sleep_shared_head.tsv`: latest experimental outputs, with seeds, penalties, validation and test metrics, parameter counts and exact expansion checks.
- `SHA256SUMS`: checksums of the preserved source and result files.

## Run the latest experiment
From the repository root, in a Python virtual environment:

```sh
python -m pip install numpy scikit-learn
OPENBLAS_NUM_THREADS=1 python experiments/wake_sleep_shared_head.py
```

This overwrites the latest TSV; save the original first if necessary. The archive scripts are exploratory and may have hardcoded paths, differing dependencies or incomplete runs. Run each from `archive/` as appropriate after inspecting its source and command-line options. `requirements.txt` lists common dependencies across the archive, not a fully locked environment. No claim is made that every historical experiment has been independently rerun or that all prior summary statistics have been audited. The Lean files may require a separate Lean environment.

## Research direction
Alternate wake (external learning) and sleep (graph expansion, algebraic rewrites, primitive discovery, overlapping subspace search, residual simplification). Compare against strong fixed-model, pruning and random-search controls. Select with independent validation; preserve held-out test data. Aim to minimise supported prediction loss plus a description-length penalty, with no direct reward for abstraction level. Parameter counts are currently proxies for description length. Real-world predictive gains remain unestablished.

Suggested repository name: `self-abstracting-networks`; keep private initially. License: to be decided later.

## Related work
The individual components below are established methods; this repository combines them in a wake–sleep loop with a description-length objective and makes no novelty claim for them.

**Description length and wake–sleep**
- Rissanen (1978), "Modeling by shortest data description", *Automatica*; Grünwald (2007), *The Minimum Description Length Principle*, MIT Press. J(G) = L + λC(G) is a two-part code once C is measured in bits.
- Hinton & van Camp (1993), "Keeping neural networks simple by minimizing the description length of the weights", COLT. MDL applied to network weights.
- Hinton, Dayan, Frey & Neal (1995), "The wake-sleep algorithm for unsupervised neural networks", *Science*. Source of the name; there, sleep trains a recognition model on dreamed samples rather than rewriting the graph.

**Library learning and exact rewriting**
- Ellis et al. (2021), "DreamCoder: bootstrapping inductive program synthesis with wake-sleep library learning", PLDI. An abstraction sleep refactors solved programs into reusable library functions: the closest analogue of primitive discovery during sleep.
- Tate, Stepp, Tatlock & Lerner (2009), "Equality saturation: a new approach to optimization", POPL; Willsey et al. (2021), "egg: fast and extensible equality saturation", POPL. Search over exact rewrites with e-graphs.

**Weighted low-rank and low-rank-plus-sparse compression**
- Hsu et al. (2022), "Language model compression with weighted low-rank factorization", ICLR (arXiv:2207.00112). Fisher-weighted SVD; related to the downstream-Jacobian criterion.
- Yuan et al. (2023), "ASVD: activation-aware singular value decomposition for compressing large language models", arXiv:2312.05821; Wang, Zheng, Wan & Zhang (2024), "SVD-LLM: truncation-aware singular value decomposition for large language model compression", arXiv:2403.07378. SVD-LLM's Cholesky whitening of activations followed by truncated SVD is the covariance-weighted rewrite used in the CNN experiments.
- Li et al. (2023), "LoSparse: structured compression of large language models based on low-rank and sparse approximation", ICML. Weights as low-rank plus sparse, as in the shared-primitive-plus-residual rewrites.
- Chandrasekaran, Sanghavi, Parrilo & Willsky (2011), "Rank-sparsity incoherence for matrix decomposition", *SIAM J. Optim.*; Candès, Li, Ma & Wright (2011), "Robust principal component analysis?", *J. ACM*. Convex nuclear-norm-plus-ℓ1 relaxation with recovery conditions; a global baseline for the fixed-feature low-rank-plus-sparse problems.
- Srebro, Rennie & Jaakkola (2005), "Maximum-margin matrix factorization", NIPS 17. The minimum of (‖U‖² + ‖V‖²)/2 over factorisations of X = UV is the nuclear norm of X, so weight decay on factors acts as a low-rank penalty: a confound when factorised and dense models are compared.

**Pruning and sensitivity**
- LeCun, Denker & Solla (1990), "Optimal brain damage", NIPS; Hassibi & Stork (1993), "Second order derivatives for network pruning: optimal brain surgeon", NIPS; Frankle & Carbin (2019), "The lottery ticket hypothesis: finding sparse, trainable neural networks", ICLR.

**Function-preserving expansion and paths between solutions**
- Chen, Goodfellow & Shlens (2016), "Net2Net: accelerating learning via knowledge transfer", ICLR. Exact function-preserving widening and deepening.
- Garipov et al. (2018), "Loss surfaces, mode connectivity, and fast ensembling of DNNs", NeurIPS; Draxler et al. (2018), "Essentially no barriers in neural network energy landscape", ICML. Low-loss paths between minima, related to the "wormhole" discussion.

**Overlapping and hierarchical structured sparsity**
- Jacob, Obozinski & Vert (2009), "Group lasso with overlap and graph lasso", ICML; Jenatton, Mairal, Obozinski & Bach (2011), "Proximal methods for hierarchical sparse coding", JMLR. Convex penalties for overlapping and tree-structured (Hasse-like) supports.

**Grokking (`experiments/grokking_wake_sleep.py`)**
- Power et al. (2022), "Grokking: generalization beyond overfitting on small algorithmic datasets", arXiv:2201.02177; Nanda et al. (2023), "Progress measures for grokking via mechanistic interpretability", ICLR (arXiv:2301.05217); Gromov (2023), "Grokking modular arithmetic", arXiv:2301.02679. Fourier solutions of modular addition.
- Liu, Michaud & Tegmark (2023), "Omnigrok: grokking beyond algorithmic data", ICLR (arXiv:2210.01117); Varma et al. (2023), "Explaining grokking through circuit efficiency", arXiv:2309.02390. Weight-norm and circuit-efficiency accounts; the reason for the norm-matched `shrink` control.
- Tikeng Notsawo, Dumas & Rabusseau (2025), "Grokking beyond the Euclidean norm of model parameters", ICML (arXiv:2506.05718); Yunis, Garg, Braverman & Kakade (2024), "Grokking, rank minimization and generalization in deep learning", ICML Mechanistic Interpretability Workshop. Small ℓ1 or nuclear-norm regularisation also produces grokking when a sparse or low-rank solution exists.
- Li (2026), "Low-rank decay for grokking in scale-invariant transformers: a spectral-geometric view", arXiv:2606.04405. A nuclear-norm-like decay lowers the training fraction at which grokking occurs; the low-data effect here is consistent with it.
- Mehendale & Chopra (2026), "Subspace crystallization in grokking: rank compression tracks the phase transition", arXiv:2610.35112. Rank compression follows the onset of generalisation, and low rank forced from initialisation did not bring grokking forward; here, projection is periodic and starts after memorisation.
- Lee, Kang, Kim & Lee (2024), "Grokfast: accelerated grokking by amplifying slow gradients", arXiv:2405.20233. Reports speed-ups above 50× by filtering gradients; a baseline for any acceleration claim.

**Biology**
- Bushey, Tononi & Cirelli (2011), "Sleep and synaptic homeostasis: structural evidence in Drosophila", *Science*. Sleep-dependent synaptic downscaling.
- McClelland, McNaughton & O'Reilly (1995), "Why there are complementary learning systems in the hippocampus and neocortex", *Psychological Review*. Replay as slow extraction of shared structure.
- Zador (2019), "A critique of pure learning and what artificial neural networks can learn from animal brains", *Nat. Commun.*; Shuvaev, Lachi, Koulakov & Zador (2024), "Encoding innate ability through a genomic bottleneck", *PNAS*. Wiring compressed through the genome: an evolutionary description-length constraint.
- Dorkenwald et al. (2024), "Neuronal wiring diagram of an adult brain", *Nature*; Schlegel et al. (2024), "Whole-brain annotation and multi-connectome cell typing of Drosophila", *Nature*. Public whole-brain connectome and cross-individual stereotypy, usable to test type-level-rules-plus-sparse-residual descriptions.
