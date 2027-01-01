# Visual models for independent evaluation

Unpack the archive and run `python predict.py` in the extracted directory with NumPy installed. This reproduces the R7 comparison and a larval impulse. All amplitudes are arbitrary, including the input. The input is a vector of cell activities after phototransduction. The output is a motor-neuron drive proxy in adults or a descending-neuron drive proxy in larvae. No muscle or behaviour has been fitted.

```python
from predict import visual
src, dst, evaluate = visual('ml', 'full')
y = evaluate(src == 248071)
print(y[dst == 805010])
```

Every adult file uses array keys src, dst and T for the ordered visual body IDs, motor body IDs and fixed map from visual to motor drive. There are eleven independent max-flow allocations, one per motor group. Examples include ml for middle leg, fl for front leg, hl for hind leg, wm for wing and nm for neck. Their gains and bits/s must not be added. The adult.json file gives the dimensions, singular spectrum, relative errors, operation counts and illustrative information rates in bits per independent sample at noise fractions 0.01, 0.1 and 1. The full map includes every positive-flow edge for each group. It omits all edges with zero flow and all unmodelled dynamics.

For middle leg use method 'two' to evaluate the two-mode approximation, or 'guarded' to preserve each unit-input vector to within 10% relative Euclidean error. Arbitrary mixtures can have larger relative error. The file eyes.csv.gz contains optic column IDs and sign-oriented mode weights. A simultaneous sign flip on input and output factors leaves predictions unchanged. See stress.json for targeted comparisons and sign sensitivity.

The larval model uses string cell IDs and runs over a time by 29 array. Its first output is zero. The 26 lagged kernels include the full runout. It is a reduction of a separate unsigned recurrent model with 90% transmission. A time step has no known length in seconds.

Data are derived from Berg et al. Cell (2026), doi 10.1016/j.cell.2026.08.015 and Winding et al. Science (2023), doi 10.1126/science.add9330. The motor identity is from Virtual Fly Brain VFB_jrmc0nnw. Preserve attribution to the original datasets. [Code, methods, controls and links to original data](https://github.com/jutaipal/self-abstracting-networks/tree/urHASA-connectome-mdl/benchmarks/connectome_mdl/pathways).
