# First development pilot

Run at 1a0a0c8 with one BLAS thread, three processes. [416 fits](dev/dev.zip).
Original severe cases with 8 paired seeds 6101–6108.

| n | arm | clean MSE | hidden | net | angle error | decoy motion |
|---:|---|---:|---:|---:|---:|---:|
|256|anchor_low|.006658|.3280|.1795|.0830|.0040|
|256|split|.005660|.4056|.4033|.1035|.1050|
|256|fixed|.005763|.3848|.3844|.0990|0|
|256|coupled|.005751|.3804|.3801|.1117|.0020|
|1024|anchor_low|.000882|.8956|.8953|.0513|.00065|
|1024|split|.000892|.9329|.9246|.0849|.1113|
|1024|fixed|.000906|.9331|.9258|.0990|0|
|1024|coupled|.000929|.9093|.9066|.1111|.0051|

The dominant alternative explanation survived. Lowering only anchor
penalties at the joint stage was competitive at n=1024. The local split
path failed its strong criterion. It moves decoys about as much as the
initial angle error of real candidates, and fixing candidates matches its
net recovery. Its mean permuted test R² was −.0328, with substantial false
effects (decoy MSE .151). With anchors intact and weak effects absent its
decoy MSE was 2.25e−7 versus 4.44e−9 for anchor_low. Static uses renewed
marginal-energy rival penalties instead of predictive feedback.
These pilots used multiple comparisons and are exploratory.

A candidate whose angle is initially close can often compensate via the
readout. Next test a wider error and integrate evidence over possible
directions before granting predictive weight, charging for searching
multiple directions instead of selecting the largest gain. Keep an
identical no-motion arm and test multiplication-only updates.
