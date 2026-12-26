# DREAM PrixFixe / LegNet + Biophysical Upgrades (`dream_prixfixe_biophys`)

Two-stage evaluation testing whether adding our biophysical inductive biases (**per-base poly(dA:dT) & local-GC channels**, **positional-binned `logsumexp` partition-function pooling**, and **multi-scale $k$-mer + poly(dA:dT) orthogonal residual**) strictly improves the DREAM 2022 **PrixFixe / LegNet** architecture under a GAME-compatible interface.

## Stage 1 (Matched-$N$ CPU Benchmark on de Boer 2019 Panel 2, GAME Native == HTTP)
Run head-to-head on $N = 8{,}033$ intact 80-bp yeast promoters (`train=4,849, val=1,625, test=1,559`, zero canonical reverse-complement overlap):
```bash
OPENBLAS_NUM_THREADS=4 OMP_NUM_THREADS=4 python3 benchmarks/dream_prixfixe_biophys/stage1_prixfixe_biophys_game.py
```

## Stage 2 (GPU 6.7M DREAM Official Training & Private Leaderboard)
Requires a CUDA GPU and the official DREAM 2022 dataset from Zenodo record `7395397` (`train_sequences.txt`, 6,739,258 yeast promoters):
```bash
# 1. Pure DREAM PrixFixe / LegNet (~1.7M params)
python benchmarks/dream_prixfixe_biophys/train_dream_6m_gpu.py \
    --arch pure --train-file /data/dream/train_sequences.txt \
    --channels 256 --blocks 6 --epochs 20 --batch-size 1024 --amp \
    --out-dir runs/dream_6m_pure

# 2. Biophysical-Upgraded DREAM PrixFixe / LegNet (~1.7M params, matched budget)
python benchmarks/dream_prixfixe_biophys/train_dream_6m_gpu.py \
    --arch biophys --train-file /data/dream/train_sequences.txt \
    --channels 256 --blocks 6 --epochs 20 --batch-size 1024 --amp \
    --out-dir runs/dream_6m_biophys
```

Verify the full pipeline end-to-end on CPU in seconds:
```bash
python3 benchmarks/dream_prixfixe_biophys/train_dream_6m_gpu.py --smoke-test
```
