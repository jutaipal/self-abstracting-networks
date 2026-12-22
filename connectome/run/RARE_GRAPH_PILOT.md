# Subtractive local maxima, 22 December 2026

User direction: “OK, and use subtraction and not division to determine local max. this is critical”

For D null draws rank by D times observed count minus the sum of the D null counts. This is the exact integer numerator of observed minus expected, with a common positive multiplier within a screen. Peaks, ties and shoulders compare that integer. The live checkpointed screen already used this algebra. New scores.tsv files append excess_numerator and draws for lossless replay. Older files recover the numerator from rounded excess and reject ambiguous values. All 5,853 rows in the uploaded fly snapshot agree with independent reconstruction from the reported count and expected value. A regression test pits 150 versus 100 against 10 versus 1 and 2 versus zero. The first wins with excess 50.

## Planted component pilot

Run from connectome/run with Python 3.10+.

    nohup python rare_graph_pilot.py > replicate.json 2> replicate.err
    nohup python -m unittest test_excess_score test_graph_autoseed test_owner test_owner_search test_overnight > check.log 2>&1

Components contain a reciprocal four-clique and two sink vertices receiving nested subsets of its outputs. C counts each of ten possible component types once. Integer matrix multiplication weights those counts by independent disjoint component multiplicities, exactly including single extensions. The common (1,1) component is planted 300,000 times, the rare component 30 times. Paired seeds 9400–9431 use Poisson(3) background per type in the observed and 199 null samples. A separate 5% empirical maximum test uses all 14 keys in one family. This pilot isolates selection under known noise. It does not test full recursive adaptive inference, overlapping motifs or degree-preserving rewiring. Raw counts, null sums and calls are in rare_graph_results.json.

| Rare component | Strict peak | Strict shoulder | Legacy peak or shoulder | Passes maximum test |
|---|---:|---:|---:|---:|
| (7,7), separate | 32 | 0 | 32 | 32 |
| (1,7), one stronger neighbour | 0 | 32 | 20 | 32 |
| (1,7), also 90 copies of (1,3) | 0 | 0 | 0 | 32 |

None of 32 pure-noise screens passed the maximum test. Local maxima alone occur under noise. The two-rival failure is caused by the neighbourhood and shoulder definition even with exact subtraction. Retain full scores for auditing. No threshold or shoulder rule was changed.
