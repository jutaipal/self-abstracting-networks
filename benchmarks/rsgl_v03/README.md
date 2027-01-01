# RSGL v0.3 (`rsgl-v03-adjoints-rewrites-discovery`)

Systematic attack on all five v0.2 strong-model frontier markers (`M1..M5`):
- **M2 (`rsgl_v03_rewrite.py`):** Confluent typed graph rewrite compiler (`R1..R12`), Newman critical-pair verifier, guarded regularity precondition check, and `45.9%`/`58.4%` pre-execution AST search deduplication.
- **M5 (`rsgl_v03_adjoint.py`):** Exact reverse-mode AST VJP (`err = 1.47e-11` vs finite diff) + Levenberg-Marquardt Gauss-Newton solving deep 5-stage early (`D1`) and simultaneous two-site (`D3`) obstructions with `0%` false injection on `D4`.
- **M3 (`delocalized_group_testing.py`):** Infinitesimal sign-discontinuity $O(\log V)$ active counterfactual binary group testing solving `100%` of unknown indexed (`I5a`) and randomly permuted shifted-V structural hub/leaf (`I5b`) global XOR tasks (`0%` FP on `I4`; honest `0%` wall on read-only regular `I5c`).
- **M1 (`primitive_distillation.py`):** Scale-invariant equivariant stencil distillation of hidden `curl_cycle` (auto-verified Hodge-zero) & `deg_scale` (`R² = +1.000` zero-shot transfer, `0%` null FP) + autonomous unbiased MDL synthesis of the exact 2-register BFS parity automaton (`100%` acc on unseen `V=20..26` odd cycles).
- **M4 (`weak_pair_pooling.py`):** Stability selection vs. multi-task hierarchical pooling (`M=1→2→4→8` lifting `R4` `20% → 40% → 80% → 100%` at `0%` `R5` FWER, plus exact `0.6×` SNR MDL floor).
- **Lean 4.16.0 (`proofs/RSGLv03Theory.lean`):** 7 new machine-checked theorems (`Thms 44–50`, `93` total verified in branch; `0 sorry`, `-DwarningAsError=true`).

## Quick Replay

```bash
bash benchmarks/rsgl_v03/replay_v03.sh
```
