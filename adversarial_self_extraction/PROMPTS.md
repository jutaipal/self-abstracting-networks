# Verbatim User Prompts — Adversarial Self-Extraction

## Prompt 1 (2026-12-29 02:37 UTC)
- **Branch:** `adversarial-self-extraction`
- **Model:** Gemini 3.1 Pro / Antigravity (`Gemini Neon (High)`)
- **Hardware:** Linux x86_64, 32 CPU cores, 156 GiB RAM, NVIDIA GeForce RTX 3060 (12 GB VRAM), PyTorch 2.8.0+cu128

```text
OVERNIGHT RESEARCH MISSION — Adversarial Self-Extraction

Work autonomously for approximately 8 hours on a separate research branch. Use available local compute, CPU and GPU. Use nohup, checkpoint regularly, preserve intermediate results and commit frequently. Do not purchase compute or modify main.

Read the relevant work in jutaipal/autoseed_graph and jutaipal/self-abstracting-networks, particularly the adversarial self-abstractor and the compression theory on particular-algorithm-objective.

OBJECTIVE

Develop a general algorithm that extracts the simplest adequate interpretable generative model from observations.

The interpretable model generates data.
An unrestricted neural discriminator distinguishes real from generated data.
Analyse the discriminator's residuals to discover missing generative mechanisms.
Translate these into explicit, reusable and interpretable rules.
Repeat, inventing stronger discriminators when necessary.

Allow features to emerge, fragment, merge, specialise and disappear. Investigate both overrepresented and underrepresented patterns.

The central challenge is AUTOMATIC conversion of discriminative evidence into generative structure.

THREE INITIAL BENCHMARKS

1. SYNTHETIC WORLDS

Construct inexpensive generators with known ground truth, including recursive grammars, cellular automata, interacting dynamical systems and hierarchical rules with rare exceptions.

Vary noise, sample size and mechanism complexity.

Include observationally indistinguishable mechanisms that require interventions to distinguish. Ask the algorithm to identify its uncertainty and propose the most informative additional observation.

2. HANDWRITING

Use Omniglot.

Initially expose only finished character images. Discover an interpretable generative drawing program involving strokes, shapes, composition and transformations.

Keep actual pen trajectories hidden from discovery and model selection. Subsequently evaluate whether the inferred drawing programs recover genuine human stroke structure and ordering.

Compare against established probabilistic program induction approaches where feasible.

3. MUSIC

Extend the existing Autoseed music work using Mozart and Haydn, with documented public-domain score editions at least 95 years old.

Discover hierarchical generative rules from intervals through phrases and larger musical structures.

Test whether authentic-versus-generated discrimination decreases while composer-specific distinctions persist.

Preserve the existing generator as a baseline.

COMMON EVALUATION

Compare:

A. Existing domain-specific generator.
B. Simple statistical baseline.
C. Autoseed extraction without adversarial revision.
D. Adversarial self-extraction.
E. Neural generator where affordable.

Measure:

- Independent discriminator accuracy and uncertainty.
- Held-out predictive performance.
- Model plus residual description length.
- Ground-truth mechanism recovery where available.
- Diversity, originality and memorisation.
- Rare mechanism recovery.
- Sample and computational efficiency.
- Improvement across successive abstraction cycles.

Use fresh independent discriminators, grouped train/validation/test splits, multiple seeds, appropriate permutation controls, deliberately defective generators and ablations.

Never treat failure to discriminate as proof of equivalence. Establish discriminator power.

PRIORITIES

First establish a working end-to-end adversarial revision loop on synthetic data. Demonstrate that it discovers at least one deliberately omitted mechanism without being told its identity.

Then attempt transfer to handwriting and music.

Prefer a genuinely working general algorithm over three independently hand-engineered demonstrations. Keep domain-specific representations separate from the common abstraction machinery.

If one task is blocked, continue the others.

Maintain an overnight research log. Preserve code, datasets or manifests, seeds, raw results, failed approaches, mathematical assumptions and computational costs.

Produce a concise morning report identifying what worked, what failed, what remains unidentified and which experiment should be performed next.

Do not claim novelty or breakthroughs yourself. Submit promising findings for independent evaluation.
```

## Prompt 2 (2026-12-29 10:31 UTC)
- **Branch:** `adversarial-self-extraction`
- **Model:** Gemini 3.1 Pro / Antigravity (`Gemini Neon (High)`)

```text
OK, please briefly summarise, did it work or not? and did you try autoseed graph? then go on
```

## Prompt 2 (2026-12-29 10:31 UTC)
- **Branch:** `adversarial-self-extraction`
- **Model:** Gemini 3.1 Pro / Antigravity (`Gemini Neon (High)`)

```text
OK, please briefly summarise, did it work or not? and did you try autoseed graph? then go on
```

## Prompt 3 (2026-12-29 12:36 UTC)
- **Branch:** `adversarial-self-extraction`

```text
OK, can you check what the other thread is doing, and see if we have something to contribute to that?
```

## Prompt 4 (2026-12-29 12:37 UTC)
- **Branch:** `adversarial-self-extraction`

```text
OK, write your findings also to the other thread
```

## Prompt 5 (2026-12-29 12:48 UTC)
- **Branch:** `adversarial-self-extraction`

```text
yes, and try to self abstract the best current models to see if they improve
```
