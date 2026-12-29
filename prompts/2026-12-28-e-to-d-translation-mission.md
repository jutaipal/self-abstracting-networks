# Prompts — `e-to-d-translation-mission` (Translating Existing Knowledge $E$ into Data $D$)

- **Date:** 2026-12-28
- **Assistant / Model:** Antigravity — Gemini (High reasoning)
- **Associated branch & commit:**
  - `e-to-d-translation-mission`: `3deab55` (`e_to_d_mission/MISSION.md`)

## Verbatim Prompts

1. `2026-12-28T18:43:14Z`
> OK, lets think a bit, look at the self-abstracting-networks repo. We have Data (D) which we know how to inject, and existing knowledge (E) which we fail to incorporate well. Bitter lesson and all. Can you review the repo (use gitingest to summarise) and comment. We have attempted to EKI the graph, and EKI between cycles of the adversarial self abstractor. Where can we go, or is the current path OK?

2. `2026-12-28T19:17:52Z`
> OK, I like this, translate E to D and feed it, rather than injecting. this is like the 3rd way (it did fail I think though, not very popular). If you agree, can you add mission to the repo ? but I also think this is the road well travelled? or is it?

3. `2026-12-28T19:18:54Z`
> also, naive feeding leads to catastrophic forgetting, so we need to feed the medicine with the food?

4. `2026-12-28T19:21:46Z`
> I was thinking injecting the features to the data as it is, not alternating. I know it comes at a cost, but injecting always does, no? test your fastest test and DNA test also.

- **Resulting commit:** `e-to-d-translation-mission`: `7762c93` (`run_gb1_e_to_d_test.py`, `run_dna_e_to_d_test.py`, `RESULTS.md`, raw JSONs)

5. `2026-12-28T19:27:53Z`
> how about just math. For features fi, and observations oi, solve to find optimal algorithm a to derive oi within error e. assume solution is low dimensional, and that there is high dimensional random noise. I know probably hard for current tools, but the cavalry is coming. when can this be solved? graph may be optimal in the general, but we never have general. we want particular algo, as no general algo that is optimal for all particulars exists. is this the formalism we want? and if it is, write it down and leave for the next models to solve please. if not, lets discuss to find the formal definition of the objective

6. `2026-12-28T19:33:35Z`
> so use approximate solver on the graph and then train?

7. `2026-12-28T19:34:22Z`
> reweigh the features to allow the AI to learn, then extract to interpretable and reweigh them back to what they were?

8. `2026-12-28T19:34:59Z`
> so kind of mixture of analytical prior, D injection and adversarial-self-abstraction

9. `2026-12-28T20:29:03Z`
> OK, the predictive performance is bit shorthand, it means generalisable predictive performance (performance - overfitting) in most case (unless it is a search algorithm, for which memorising is key)

- **Resulting commit:** `e-to-d-translation-mission`: `b2e2c06` (`e_to_d_mission/PARTICULAR_ALGORITHM_FORMALISM.md`)

10. `2026-12-28T20:30:27Z`
> or should it just be memorising is OK if you are building a causal model and memorising correlates? is that formally correct?

11. `2026-12-28T20:30:50Z`
> not is missing

12. `2026-12-28T20:31:43Z`
> but temporary memorising is critical, collapse of correlate memory later during abstraction is perhaps the way?

13. `2026-12-28T20:32:56Z`
> OK, add if you think it is formally correct. memorising counterexamples to kill false hypothesis is also valuable

- **Resulting commit:** `e-to-d-translation-mission`: `45d7c2c` (`e_to_d_mission/PARTICULAR_ALGORITHM_FORMALISM.md` Section 1b)

14. `2026-12-28T20:35:17Z`
> lets go on with the practical path, review progress on the repos and suggest productive directions

15. `2026-12-28T20:52:15Z`
> OK, try the DNA flagship, but the foundation should win over the specialists to make headway, otherwise it is just rube goldberg

- **Resulting commit:** `e-to-d-translation-mission`: `e4447b4` (`run_dna_flagship_foundation_vs_specialists.py`, `DNA_FLAGSHIP_AUDIT.md`, v1+v2 3-seed JSONs)

16. `2026-12-28T22:34:16Z`
> so in short, what was the outcome, what to do next?

17. `2026-12-28T22:35:54Z`
> OK, do all of these

18. `2026-12-29T01:27:43Z`
> OK, are we making progress, or are we stalled?

- **Resulting commits:**
  - `TFin3D` (`pilot/housekeeping-tier4-expansion`): `19c3d9e` (`pfmc2/expand_housekeeping_tier4_boltz2.py`, `housekeeping_13tf_pfms.json`, `results.md`, `results.json`, validated `ZBTB33_MA0527_2_boltz2.pfmc2`)
  - `self-abstracting-networks` (`pilot/foundation-c176-173tf-and-evoflow-moddrop`): `1031cdf` (`fiberseq_evoflow_moddrop_173tf_gpu_game.py`, `human_statmech_foundation_c176_173tf_gpu_game.py`, `OPTIONS_1_2_3_SUMMARY.md`, raw JSON results)

