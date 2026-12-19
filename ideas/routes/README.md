# Can a graph learner reach the same answer sooner?

**Yes, in a small search over compositions of known operations.** For eight-step paths a forward and backward calculation recovered the same fitted program as exhaustive search in every run. On the ten solved pairs the median time ratio was **4.79×**. Both methods missed two rare exceptions. The most informative failure came when the training graphs hid the order of the operations. No search method in the pilot recovered the ordered program there.

[Protocol committed before scoring](https://github.com/jutaipal/self-abstracting-networks/blob/2f8b6e2e9aadb7234326e9b8125d9349677bd389/ideas/routes/PROTOCOL.md) · [Search code](solver.py) · [Evaluator](pilot.py) · [All pilot runs](pilot.tsv) · [Follow-up](probe.py) · [Follow-up runs](probe.tsv)

## One graph problem with a known answer

Each edge colour takes a node to a successor. A hidden program follows a word such as blue, red, red, green. When one of eight flags is active, a different word applies. The learner knows the word length and the possible form of the switch. It must infer both words and the relevant flag. Each example has a fresh labelled graph and start node. The learner observes a noisy final node for 96 training cases and 64 validation cases. Training and validation each use a 15% label replacement rate.

At test time we generate new graphs, including graphs where several nodes can lead to the same successor. We force the true switch off and on for the same starts. Solving a case requires the correct common word, exceptional word and switch, plus at least 95% correct predictions in each of the four test groups. Endpoints on the new graphs are never search inputs.

## The shortcut is an identity

Write a word as a prefix $p$ and suffix $s$. Their transformations on example $i$ are $P_i$ and $S_i$. For start node $x_i$ and observed training endpoint $y_i$, a vote for the word satisfies

$$
S_i(P_i(x_i))=y_i \quad\Longleftrightarrow\quad P_i(x_i)=S_i^{-1}(y_i).
$$

The right-hand side follows by applying the inverse, available because training edges of each colour are permutations. Compute every prefix from the start and every reversed suffix from the noisy endpoint. Join on **both** example and middle node, counting every matching prefix–suffix pair, including collisions. With four colours and length eight this uses two lists of 256 half words per example. A new graph needs only the learned forward word, even when its transitions have no unique inverse.

Let $h(w)$ be total hits for word $w$ and $h_j(w)$ its hits where flag $j$ is on. For each candidate flag the optimal number of training hits is exactly

$$
\max_p [h(p)-h_j(p)] + \max_q h_j(q).
$$

Here $p$ and $q$ denote **complete** common and exception words. The two terms use disjoint rows. Both exact methods exploit this separation. Both require at least four extra training hits and two extra validation hits for a switch, with a validation threshold for abstention. The timing comparison isolates how the words get their votes.

For $R$ possible words, $n$ examples, and even length, the two lists contain $2n\sqrt R$ entries. The implementation also pays for inversion, sorting, joining, each matching pair, and a dense table of $R$ counts per flag. With $V$ nodes and uniformly random independent endpoints, $nR/V$ hits are expected. Highly repetitive graphs can produce far more matches. The method still has exponential dependence on word length. It is an example of using a known identity to reorganise search.

## Results from the fixed pilot

| Length | Words | Exhaustive solved | Split search solved | Local solved | Random solved | Exhaustive ms | Split ms |
|---:|---:|---:|---:|---:|---:|---:|---:|
| 4 | 256 | 11/12 | 11/12 | 7/12 | 10/12 | 0.54 | 2.03 |
| 6 | 4,096 | 12/12 | 12/12 | 0/12 | 5/12 | 5.59 | 3.23 |
| 8 | 65,536 | 10/12 | 10/12 | 0/12 | 0/12 | 96.27 | 20.75 |

Times are medians over all 12 switch tasks at each length, including fitting and validation. Median **paired** speedups were 0.27×, 1.99× and 4.76×. At eight steps the split search was faster on all 12 paired runs. Timing order was randomised, with one reading per implementation per task on a shared CPU. Small cases favour exhaustive search. Absolute timings and the crossover are implementation dependent. All training votes and final decisions agreed across the two exact solvers on all 72 tasks, including controls.

- At eight steps both exact methods got the common route right every time. Seed 18101 had one active training case and none in validation. On 18103 the rare word matched three of four active training cases, below the four-hit threshold. Both are retained as failures. Filtering noise can cost real exceptions.
- Single-route controls produced no spurious switches in 12 trials. Both exact solvers abstained on all 12 random-label tasks. These small controls do not bound the false-positive rate tightly.
- Local search used four random starts per group and four rounds of parallel one-symbol changes. Random search got as many attempted proposals. They examined different numbers of distinct words. On the eight-step switches their median times were 25.61 and 16.44 ms. Both abstained on all 12. These are limited-budget controls. A faster failure does not establish a shortcut.
- With training and validation restricted to cyclic shifts, every method solved 0/12 switch programs. The split solver accepted a model in all twelve. On fresh permutation graphs its mean common-route accuracy was 0.78%, approximately chance. Cyclic shifts commute. Every reordering with the same colour counts therefore agrees on every possible training observation from that family. More samples from the same family cannot resolve the order.

## Two questions that break the symmetry

This was a **post hoc experiment** motivated by the last failure. It uses 24 fresh seeds, a single six-step word and no exception, so it isolates order identifiability. Start with 160 noisy observations on commuting graphs. Retain every word tied for the highest hit count, a median of 60. Give each query method the same shuffled, unlabelled pool of 16 new graphs, 14 commuting and two independent random permutation graphs. Hide the generating family. Select two rows before obtaining the corresponding noisy labels. Keep the word with the most new hits among the initial ties, breaking remaining ties by word index.

| How observations are selected | New labels | Exact route | Mean endpoint accuracy on new many-to-one graphs |
|:--|--:|--:|--:|
| No extra observations | 0 | 0/24 | 1.39% |
| Random | 2 | 4/24 | 17.93% |
| Count pairs of colours whose order changes the result | 2 | 22/24 | 91.88% |
| Maximise disagreement among tied words | 2 | 22/24 | 91.88% |

For colours $a,b$ the first score counts cases where $a(b(x)) \ne b(a(x))$ at the proposed start. The second score minimises $\sum_z n_z^2$, with $n_z$ the number of tied programs predicting destination $z$. Dividing that sum by the square of the total gives the probability that two independent uniform draws from the tied set agree. This second method does not need the commutation hypothesis.

Both rules picked the same two informative graphs on every seed, so these are **one** set of outcomes. Random selection picked 8 of 48 possible informative observations over the trials. The pool was deliberately designed to contain exactly two graphs from a different family. A generic detector of graph novelty might work equally well. Label budgets match, search costs differ. No claim about query speed or neural self-abstraction follows.

## What would count as a breakthrough?

Separate **finding an equivalent computation faster** from **finding evidence that rules out an incorrect equivalence**. The first is possible with algebra alone. The second requires informative variation or additional assumptions. Here the solver is given composition, the vocabulary of edge types, the path length and the possible switch. It learns a program inside that family. It does not inspect or rewrite a trained neural network.

The harder test is whether a learner can propose an equivalence between two of its own subcircuits, find an input on which conflating them would matter, and compress only the parts that survive that test. A rare contradiction should be able to restore the relevant distinction. Evaluate on hidden transformation families and new graph sizes with equal access to observations and a control that simply prefers unfamiliar graphs. Include some tasks where the proposed equivalence is exact, others where it breaks on a rare context, and some where it cannot be decided from available observations. Require calibrated abstention on the latter. Keep final test graphs outside any probe pool, count all queries, and compare against direct solvers as well as local training. Reusing this public pilot to tune the next method makes it development data.

## Reproduce

From this directory, using Python 3.12 and NumPy 2.3.5, run the following in a fresh checkout. The first two commands regenerate the TSVs and replace the original timing measurements.

```bash
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1
python pilot.py
python probe.py
python -m unittest -v test_routes
```

In the pilot table, permutation0 and merge0 are accuracies with the designated flag off. Columns ending in 1 force it on. Null rows leave these blank. For the null, exact and solved mean abstention. The exact_hits column is an evaluator diagnostic counting the entire training hit table for each task. It is recorded identically across arms. The vocabulary column counts distinct scored words. In the follow-up, changed counts selected graphs drawn from the non-shift pool and corrupted counts observed labels that differ from the true node.
