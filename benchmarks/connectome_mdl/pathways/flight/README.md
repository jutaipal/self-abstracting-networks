# Where is the flight computer?

1 January 2027 • SAN • urHASA-connectome-mdl • base 82ea7a024a4ae021881169b9951e96c295d6a877 • numerical snapshot 6312eaecdbec9837c0412ce1cb2df160aa8fb6ca. [Four-page brief](Flight-control.pdf) · [parent routing model](../README.md) · [input prompt](https://github.com/jutaipal/self-abstracting-networks/blob/prompts/prompts/2027-01-01-flight-control.json). No shared API changes.

## Where to look

[Flight biomechanics](https://doi.org/10.1098/rstb.2015.0388) suggests a useful near-hover model with a force command and three moments. The optic lobes extract visual motion, the [central complex](https://doi.org/10.1016/j.cub.2018.07.002) can represent heading relative to visual cues, and descending neurons reach thoracic flight neuropil. Local pathways from [halteres](https://doi.org/10.1016/j.cub.2025.12.024) give fast timing and rotational feedback. Multiple sensory and control loops overlap.

|Motion|Input and computation|Output and evidence|
|---|---|---|
|Forward|Compare panoramic motion with desired speed, stabilised by [airflow sensing](https://doi.org/10.1073/pnas.1323529111)|Pitch and force magnitude. [DNg02](https://doi.org/10.1016/j.cub.2022.01.008) contributes to amplitude and steering. A unique forward-speed cell is unresolved.|
|Sideways|[Lateral visual flow](https://doi.org/10.3389/fnbeh.2013.00076) interpreted with forward flow|Bank directs force sideways. Yaw reduces sideslip. A single lateral circuit was not identified.|
|Vertical|Downward flow activates [LPT27 and LPT49, then DNa10](https://doi.org/10.1016/j.cub.2026.10.049)|b3, i1, i2 reduce stroke amplitude and lift. DNa10 activation causes descent. This is a vertical motion reflex, distinct from absolute height estimation.|
|Roll|Fast [rate and accumulated error feedback](https://doi.org/10.1098/rsif.2015.0075)|Differential stroke amplitudes generate restoring torque. No unique subtraction cell is established.|
|Pitch|[Angular rate and its integral](https://doi.org/10.1126/sciadv.abo7461) modulate forward stroke reach|b2 contributes preferentially to the rate response, b1 to the integrated response. Their identity as readouts does not locate an integrator.|
|Yaw|Rotational flow, body rotation and heading error|Wing rotation changes drag asymmetrically. [DNa15 and DNb01](https://doi.org/10.1016/j.cub.2023.12.047) contribute to coordinated rapid turns, which include roll. They are not isolated yaw actuators.|

## Anatomical test

We used the [Berg et al.](https://doi.org/10.1016/j.cell.2026.08.015) flow supplements and fixed the positive mixing rule of the parent study. Filter the entire adult allocation by wing motor domain wm. The three separate sensory graphs are visual, mechanosensory and mechanosensory_proprioceptive. They overlap and cannot be summed as a simultaneous capacity. The last two categories contain heterogeneous afferents, so neither is a pure haltere model. The paper-guided labels were supplied after the original transfer map was defined. Neither urH-ASA nor a new regression inferred biological functions here. This is a readout-aware SVD experiment.

[Virtual Fly Brain](https://www.virtualflybrain.org/) MaleCNS identifiers, left then right, were joined to bodyId. [LPT27](https://www.virtualflybrain.org/term/FBbt_00053288/) 557838, 11117 projects to DNa10 523329, 10379. Four positive route edges were observed, including the crossed connections. LPT49 was not independently identified. b1, b2, b3 and i1 are indexed by [lineage 16](https://www.virtualflybrain.org/tags/lineage_16_nb1-1/), i2 by [left](https://www.virtualflybrain.org/term/VFB_jrmc02nw/) and [right](https://www.virtualflybrain.org/term/VFB_jrmc02nv/), tp1 by [left](https://www.virtualflybrain.org/term/VFB_jrmc02zp/) and [right](https://www.virtualflybrain.org/term/VFB_jrmc02zo/). Exact IDs are in [checks.json](results/checks.json). In [control.json](results/control.json), upstream rows are LPT27 L/R, columns DNa10 L/R. Downstream rows are DNa10 L/R and columns b3 L/R, i1 L/R, i2 L/R.

The six largest entries after summing direct flow over DNa10 cells were the six predicted altitude-related motor cells, together 0.0698/0.0831. Twenty combinations of three intact muscle pairs among the six named pairs give one combination at least this large. This is descriptive. It is neither a blind biological discovery nor a population p-value. The identical direct ranking across the three flow allocations reuses the same edges. DNa10 reaches 26 motor endpoints directly under the allocation. Direct routing to other cells is not necessarily functional recruitment. Zero flow on an anatomical edge is possible. Full direct values and denominators are saved.

## What the equations test

**Hover mechanics.** In a right-handed world frame near level hover, x'' = g θ, y'' = −g φ, z'' = ΔF/m, and the angular accelerations are the applied moments divided by the corresponding principal inertias. State order is x,y,z, their velocities, roll,pitch,yaw, and body rates. control.py rescales nonzero gains to one and computes ranks of [B, AB, A²B, A³B] as blocks are added. The sequence 4,8,10,12 is also immediate by following the four independent chains of lengths 2,4,4,2. With a missing pitch or roll torque the rank drops to 8. Losing yaw or lift leaves 10. This establishes local controllability in an idealised system without delays, drag, actuator limits or a sensor model. The map from muscle activity to these independent forces and moments has not been estimated. State controllability says nothing by itself about observability or closed-loop stability.

**Sensor-to-motor reduction.** The baseline T has 67 output rows and 3,185 visual columns. For each left/right pair in order b1, b2, b3, i1, i2, tp1, form a sum then a difference, followed by the pooled b3, i1 and i2 sum. Together these are R, 13 rows with one dependence. Relative error of row r is ||r(T−T̂)||₂/||rT||₂. Overall error uses Frobenius norm. Test every prefix of ordinary SVD and a grid of relative prices for the readouts. The leading right singular vectors of the stacked array of T/||T||F and the individual normalised rT rows scaled by sqrt(price/13) minimise the weighted squared projection residual for fixed width. We then select on the actual maximum error constraint. The grid does not establish minimal rank over all feasible factorisations. The whole input basis is available and used. This is deterministic approximation, not cross-validation.

Five ordinary modes give 9.87% global error, yet the b3 difference has 95.05% relative error. At ten modes the baseline gives 92.96% on this difference versus 0.69% with the new objective. For the joint 10% criterion, ordinary truncation needs 52 modes. The best tested price gives 10 modes, 9.84% overall and 9.34% worst selected error, using 64,963 dense scalar operations. The other 55 outputs together incur 10.34%. We explicitly tested an input in the omitted subspace that loses its whole response. Relative errors scale to their own signal energy. The selected modes may serve differential responses without being the neurons or computations that generate those responses.

**Held inputs and controls.** The graph solver independently checks forward and reverse propagation. Each of the three graph partitions has a separate test of preserving the twelve selected motor rows exactly by adding their discarded components. At 10% global error the visual, mixed mechanosensory and proprioceptive partitions require 5, 14 and 33 conventional modes. The weighted search ran only on vision. For 1,024 independent Gaussian visual probes, worst selected error over probe vectors was 8.79% and overall error was 9.66%. These probes exercise the implementation, not biological generalisation. Each result reproduced byte for byte with the same seeds. All PDF pages were visually checked.

**Open goal.** Predict six-axis flight from new sensory histories. **Where we stopped.** This model ends at unsigned drive and does not estimate motion direction or tonic wingbeat phase. **Clues.** Measured altitude and pitch feedback, the known b3/i1/i2 convergence, and fragile left–right differences. **Likely unlock.** Align signed and delayed responses of identified cells with wingbeat-resolved kinematics and six-axis forces. Withhold animals and perturbation directions. Compare a stimulus-only model, the frozen graph and dynamic alternatives on correction latency, sign and magnitude, including cross-axis errors.

## Execute

The 10-mode projection is in [protected.npz](results/protected.npz). Body IDs are in src and dst. For a single visual input vector x, evaluate left @ (right @ x), then multiply by readouts. The selected exact rows have their own dst order in [wing12.npz](results/wing12.npz).

~~~python
import numpy as np
z=np.load('results/protected.npz')
x=np.ones(len(z['src']))
y=z['left'] @ (z['right'] @ x)
print(z['readouts'] @ y)
~~~

From the SAN root using [the same dependencies as the parent](../README.md), no recordings are needed.

~~~bash
set -eu
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1
cd benchmarks/connectome_mdl/pathways/flight
export PYTHONPATH="$PWD/.."
work="$(mktemp -d)"
mkdir "$work/out"
nohup python ../adult_data.py "$work/adult"
nohup gcc -Wall -Wextra -O3 -fPIC -shared ../dag.c -o dag.so
nohup python inspect_flight.py "$work/adult" "$work/out"
nohup python control.py "$work/adult" "$work/out"
diff -qr results "$work/out"
nohup python brief.py "$work/Flight-control.pdf"
~~~

The brief reads the committed outputs. Byte comparisons assume the same linear algebra and archive libraries. Prompt record on branch prompts under prompts/2027-01-01-flight-control.json.
