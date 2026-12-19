# Where would a coordinated jump help?

[Do circular paths suffice?](CIRCULAR.md) · [Larger paired experiment and GPU runner](OVERNIGHT.md) · [Standalone script](wormhole.py)

**Look for a lost distinction inside a shared response.** A group of neurons can fire together across many layers while the small difference between their firing strengths carries the exception. Check whether an earlier layer predicts a repeatable residual that the later layers have discarded. Then ask whether every available local update is insensitive to that residual.

There are two separate results here. A constructed case has an exact obstruction. In 80 trained networks, long co-firing chains alone were a poor indicator of whether a direct shortcut helped.

## A four-layer obstruction with an exact solution

Take two channels with common mode $u=(1,1)/\sqrt 2$ and contrast $v=(1,-1)/\sqrt 2$. Put $P=uu^\top$ and $Q=vv^\top$. The input and target are

$$
X=g u^\top + d v^\top,\qquad Y=g u^\top - 0.8d v^\top.
$$

Half the examples are zero. In the active half the common signal $g$ takes values 1 and 2 equally often. Within each group of 16, one example has a rare flag $B=1$, and $d=(B-1/16)/2$. Thus $g^\top d=0$. Both channels are positive together on every active example. Four consecutive ReLU weight matrices start at $P$. The model transmits the common component perfectly and erases the contrast.

**Why local updates fail.** On active examples all gates are open. The unedited output is $XP=g u^\top$. Its error lies along $v$. The first layer cannot receive that error because the following projection removes it. The final layer receives only $g$, which is orthogonal to $d$. All interior gradients vanish as well. Inactive examples have zero error. These are zero gradients with respect to every matrix entry, even if weights are untied.

A stronger statement holds in the region with unchanged gates. Leaving even one matrix at $P$ restricts the active output to rank at most one. The current prediction is the best rank-one approximation to $Y$, since the orthogonal common term is larger than the contrast. Consequently **no edit to a proper subset of layers can reduce squared error there**. No claim is made about a large jump changing which gates are active.

**How to cross.** For $W_j=P+\theta_j Q$, the product is $P+(\prod_j\theta_j)Q$. Pass the contrast with gain $0.8^{1/4}$ in every matrix and reverse its sign in one. The prediction becomes exact without changing any gate or adding any neuron. The [implementation](obstruction.py) computes the direction from $X^+(Y-\widehat Y)$ and routes it through the unused singular directions of intermediate activations. It does not receive $Q$. At four layers, error per example went from .0046875 to below $10^{-28}$. All 14 nonempty proper subsets of this edit left the prediction unchanged within numerical precision. [Depths 2–6](obstruction.tsv).

This is a high-order stationary point. Arbitrarily small **joint** changes with a negative contrast product reduce loss. It is not a strict local minimum.

## How a positive pathway approaches the obstruction

Let all contrast gains equal a positive $s$, and use half the mean squared vector error. For $m$ layers its partial derivative along each contrast is

$$
\frac{\|d\|^2}{n}(s^m+0.8)s^{m-1}.
$$

The full matrix gradients are this scalar times $Q$. With simultaneous gradient descent the gains remain equal. For $0<s\le1$, $m\ge2$ and $1.8\eta\|d\|^2/n<1$, the next gain is positive and strictly smaller. Induction proves it can never cross zero, although the target has negative sign. A common signal passes normally while the contrast shrinks toward zero. The derivative also explains why a depth threshold of three is suggestive. Suppression near zero is linear for two factors and higher order for three or more. There is no universal cutoff.

A separate calculation in [obstruction.tsv](obstruction.tsv) uses the normalised, **same-sign** scalar loss $(1-\prod_j\theta_j)^2/2$ and rate .1. From equal gains .05 it takes 31, 194, 2,002, 26,672 and 400,008 simultaneous updates to reach half transmission at depths 2–6. This illustrates weak gradients even without sign reversal.

## Breaking the symmetry

[Full-matrix simulations](sign.py) perturb every entry of each of four matrices by independent Gaussian noise of SD .02 around $P+s_jQ$, with independent $s_j$ uniform in [.3,.7]. All initial binary firing patterns were identical. The target contrast coefficient is −.8. Count success at a signed coefficient of −.4 or below.

| Method on the same 32 perturbed starts | Success | Mean contrast slope | Mean squared vector error |
|---|---:|---:|---:|
| Plain gradient descent, 4,096 steps | 0/32 | .0074 | .004775 |
| Adam, 128 steps | 0/32 | .0205 | .004932 |
| Flip only the final contrast sign, then Adam 128 | 5/32 | −.2352 | .002641 |
| Replace the weak direction across all four layers, then Adam 128 | **32/32** | −.7996 | <.000001 |
| Adam, 4,096 steps | **32/32** | −.8000 | .000009 |

The coordinated edit uses the weakest uncentred singular direction at the input, intermediate states and labelled output. Regress the weak output coordinate on the weak input coordinate. Distribute that fitted gain across layers by replacing each scalar coupling between successive directions, preserving the other matrix entries. Before further training, it got the sign right in 32/32 and had mean error .003097. The sign-only control swaps the last pair of output channels, which is exact for the known contrast basis. This control was sufficient with unequal but otherwise unperturbed gains.

The comparison uses full-batch gradient descent at .1 and Adam at .01. It measures the ability to fit a specified mapping, with no claim of generalisation or equal compute. Long Adam training escaped near the constructed obstruction. The exact gradient-descent impossibility requires the symmetry assumptions. [All trajectories](sign.tsv).

## Do ordinary trained networks show the diagnostic pattern?

![Correlations within and between four hidden layers](layers.png)

For each of four identity scales, train 20 fully connected networks with four hidden layers of 32 ReLUs on the [rule versus identity task](README.md). Record all six between-layer gate correlation blocks, and similarity of the real activation matrices by centred linear kernel alignment. A chain exists when three consecutive off-diagonal blocks contain connected pairs with binary gate correlation above .5. Its coverage is the fraction of H1 units from which such a chain reaches H4. This threshold is an experimental choice. [Within and between-layer matrices, scale 1](gates_1.tsv) · [Scale 5](gates_5.tsv) · [Five checkpoints per run](depth.tsv).

After 128 steps, supply two new labelled identity permutations of the training states. These resolve the earlier ambiguity. Freeze the network and separately fit a linear correction to its errors from each layer H1–H4. H1 bypasses three intervening hidden layers. H4 changes only the final readout. Each correction uses 32 weights and an intercept. Compare with continuing to train the entire network on the same expanded data.

| ID scale | Chain coverage | H1 correction MSE | H4 correction MSE | H1 beats H4 | Continue Adam 256 |
|---|---:|---:|---:|---:|---:|
| 1 | 26.25% | .0334 | .0268 | 0/20 | .0111 |
| 3 | 1.25% | .3335 | .3356 | 12/20 | .1490 |
| 5 | 0% | .6331 | .6046 | 2/20 | .3838 |
| 10 | 0% | .9570 | .7873 | 0/20 | .6825 |

**What predicted a useful shortcut?** Rank the runs within each scale and correlate the pooled ranks with H4 minus H1 test error. Four-layer chain coverage gave .017, H1–H4 activation alignment −.064, and the earlier layer's advantage in fitting the training residual .703. The corresponding advantage on a third, unused ID permutation gave .601. These are exploratory descriptive correlations. Two scales have no four-layer chains, so the small correlation is not a general test of every threshold or architecture. Only 14 of 80 runs favoured H1 over H4. Updating all layers yielded lower mean test error than the frozen shortcuts in every setting. The ordinary trials do not demonstrate the exact planted obstruction.

## A candidate test for future edits

For centred activity $H_l$ and residual $R$, the fraction $\|H_l H_l^+ R\|_F^2/\|R\|_F^2$ is the fraction of squared error accessible to an unregularised linear correction. In the exact example it falls from one to zero. On noisy data compare ridge corrections on independent counterexamples, since high-dimensional activity can fit noise. A promising location has three properties.

1. The common prediction is transmitted while an earlier representation still predicts a reproducible residual.
2. A later layer loses that ability, or transmits the distinction with the wrong sign.
3. Gradients along the missing contrast are small across successive layers. Intervene jointly only if the corrected model improves held-out predictions.

The first two probes give a proposed location. The third and a direct comparison with ordinary continuation are needed to argue that a jump actually helps.

## Reproduction

From this directory with the [same environment](README.md#how-to-reproduce), run

```sh
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1
python deep.py
python depth_summary.py
python layer_map.py
python obstruction.py
python sign.py
python -m unittest -v test_depth
```

[Deep training](deep.py) uses full-batch Adam at .004 then .002 after the reveal. Firing is measured on the original states and two fixed identity swaps, without using their labels during the first phase. Separate ridge corrections use .02 times average centred column energy. The test set crosses held-out parity states with eight newly permuted tag lists. The third training-state swap is reserved for validation. Seeds 9501–9520 are paired across scales. Perturbation seeds are 9601–9632. [Rerouting results](reroute.tsv) · [Summary calculations](depth_summary.py).
