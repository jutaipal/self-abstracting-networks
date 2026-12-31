# Open Walls & Deferred Paths (`learn-abstraction-granularity`)

Recorded per `AGENTS.md` so future stronger models can reopen abandoned paths directly.

---

## Wall 1: Autonomous Discovery of Coupled Multi-Channel State Blocks from 1-Op `pair`/`fst`/`snd` (`G11_wall_oddcycle_parity`)

- **Goal:** Autonomously compose a 2-channel coupled recursion `(even, odd)` (granularity `g=13`) strictly from 1-op elementary steps (`pair`, `fst`, `snd`, `nbr_any`, `mul`, `and_not`, `or`) on non-bipartite graphs containing odd cycles (triangles), without supplying the coupled wave constructor.
- **Where I stopped:** Pure 1-op scalar discovery learned the `g=5` two-hop macro `M2`, which solved Tree (`G1`) and Bipartite (`G2`) $\mathbb{Z}_2$ parity to `0.0000` RMSE, but leaked across triangles on `G11` (`1.5225` RMSE; GNN3 `2.5935`). Enabling the explicit generic 2-channel wave constructor (`SAN_WithPairState_Diag`) cracked `G11` to `0.0000` RMSE—proving the exact mathematical unlock, while leaving 1-op de novo synthesis of that 13-op coupled block open.
- **Clues toward a solution:** The bottleneck is compositional depth (13 atomic ops across two mutually dependent channels). Crucially, `visited_1 = or(a, b)` and `frontier = and_not(mul(nbr_any(a), m), vis)` is itself a **granularity-4 reusable frontier-update sub-block** applied *twice* (once for `a -> b'`, once for `b' -> a'`)!
- **Likely unlock:** Hierarchical abstraction (`g=4` frontier-update macro discovered first on standard BFS/shell tasks, then composed twice inside `pair(a', b')` at depth 2 instead of depth 13!).
- **Smallest discriminating experiment:** Allow `pair(u, v)` in the elementary beam over already-discovered `g=3..4` macros (not raw atoms), and test whether SAN synthesizes `P1` on `G11` in $\le 3$ macro steps without the `PairDiag` wave constructor.

---

## Wall 2: Double-Dark 3-Hop Granularity Horizon (`G12_wall_3hop_double_dark`, True $g=7$)

- **Goal:** Discover a 3-hop mediated chain `1 — 2 — 3 — 1` where *both* intermediate mediator states (`state=2` and `state=3`) have exact zero feature values (two consecutive zero-first-moment dark valleys, requiring 7 elementary ops before signal appears).
- **Where I stopped:** `SAN_Learned_Gran_IAD` (`lookahead_depth=3`, max source $g=5$) stalled at `at_seed(feat(0))` (`1.6793` OOD RMSE); `Fixed_Fine_g1_DarkL4` got `1.4995`; `MPNN_GNN_3L` outperformed SAN at `1.3317`.
- **Clues toward a solution:** A 3-hop bridge is simply a **1-hop masked step (`g=2`: `mul(nbr_any($0), $1)`) composed three times** (`step(step(step(seed, eq(2)), eq(3)), eq_seed)`), or a `g=5` 2-hop bridge composed with a `g=2` 1-hop step! Look: `M2` was learned as `or($0, mul(nbr_any(mul(nbr_any($0), $1)), $2))` with `or($0, ...)` already closed around the 2-hop jump, which prevented chaining a 3rd hop *inside* the `or`!
- **Likely unlock:** Keep **both** the inner non-union step `S_hop(h, m) = mul(nbr_any(h), m)` (`g=2`) AND the union wrapper `or(h, ...)` separable in the multi-granularity library (hierarchical macro-on-macro composition!), plus 3-layer Pioneer MPNN saliency (current Pioneer was 2-layer, so it could not even see hop 3!).
- **Smallest discriminating experiment:** Upgrade Pioneer critic from 2 layers to 3 layers and add `S_hop(h, m)` (`g=2`) to the beam on `G12`, checking whether SAN reaches `0.0000` RMSE on `G12` at lookahead depth 4 (`S_hop(S_hop(S_hop(seed, eq(2)), eq(3)), eq_seed)`).

---

## Wall 3: Scratch Local Optima Between Continuous & Discrete Paths (`S5_grid5_comp_size`)

- **Goal:** Guarantee exact scratch 1-op recovery on discrete component-size tasks (`S5`) even when continuous `nbr_mean` combinations correlate strongly on short-chain ($k \le 3$) training boards.
- **Where I stopped:** `S5` scratch discovery landed on a continuous `nbr_mean` combination (`4.94` OOD RMSE on $k \ge 4$), even though `S1`, `S2`, `S3`, `S6` all hit `0.0000` and `G8` (Tree Subtree) hit `0.0000` once `M1` was learned.
- **Clues toward a solution:** On $k \le 3$ training boards, continuous `nbr_mean` variants had slightly higher 1-step `val_screen` gain than 1-hop discrete `or(seed, mul(nbr_any(seed), eq_seed))` before Round 2 completed depth 2.
- **Likely unlock:** Maintain a small **multi-branch search beam across rounds** (top-2 competing trajectories: 1 discrete-binary trajectory + 1 continuous trajectory, pruned only after Round 2!).
- **Smallest discriminating experiment:** Run a 2-beam round search (1 binary + 1 continuous) on `S5_grid5_comp_size` and verify `0.0000` OOD RMSE with zero regression on continuous `S4_ppr_fp_src`.
