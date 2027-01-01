# Heading-relative evaluation, CONN-R02

Single, double and 807-row heading batches now accept one angle per row, checked against independent sine and cosine matrices. The two fresh runs matched byte for byte. Across 1,215 prefix endpoints for nine methods the maximum absolute difference in squared horizontal distance, vertical error or any squared rotation component versus replay.py was below 5e−8.

The rolling task starts at 3,943 positions with at least 30 ms remaining. Every origin receives its preceding 20 ms of measured motion. Each 30 ms segment then runs autonomously. We average within each movie before pooling. All 135 films are held out once. These windows overlap. Their starting positions can be inside a turn, making prediction easier. This score answers a different question from starting only at the beginning of each movie.

| 30 ms MSE reduction vs constant | Forward | Lateral | Vertical | Roll | Pitch | Yaw |
|---|---:|---:|---:|---:|---:|---:|
| Pooled | 69.8% | 88.1% | 29.0% | 62.2% | 63.6% | 37.8% |
| Test turns only, train evasions | 3.1% | 91.5% | −129.1% | 23.4% | 13.5% | 5.6% |
| Test evasions only, train turns | 69.5% | 75.2% | −27.6% | 57.0% | 58.4% | −12.8% |

The end horizon uses only the movie opening. See summary.json for RMSE, paired bootstrap intervals, comparisons and clipping. The matched D. melanogaster analysis is separate. To repeat from discovery with the same environment as the parent report, use an empty output directory.

```bash
mkdir "$work/head"
cp results/prior.npz "$work/head/"
nohup python benchmark.py "$work" "$work/head"
nohup python heading_test.py "$work/head"
```
