# Reachability, transfer, nonlinear composition, mechanism benchmarks and homology leakage

Archive ID: `2026-12-17-reachability-transfer-homology` (local identifier, not original ChatGPT ID).

- Recovered segment: 17–18 December 2026; earlier start unknown.
- Model at archive creation: GPT-6.2; per-turn historical model and reasoning effort unavailable.
- Original title, ID and URL unavailable. Descriptive title assigned for indexing.
- 20 visible user messages, retained in order. Exact timestamps only where recovered and matched; otherwise unknown. Not a complete export. Missing earlier or skipped turns and attachment bytes are not reconstructed. Quoted Claude text is part of the user's prompt.

[Machine-readable prompts](prompts.json)

## 01 — time unknown

```text
OK, what is the next direction, we need to do math again? prove it!
```

## 02 — time unknown

```text
formalise and continue please
```

## 03 — time unknown

```text
OK, go on
```

## 04 — time unknown

```text
OK, formalise and go on
```

## 05 — 2026-12-17T20:53:08Z

```text
OK, commit, and then go on. In particular, claude criticises my "humans do it therefore it must add value" statement regarding self-abstraction.&#x20;

Claude:&#x20;

"Humans do it" doesn't show that it improves accuracy on a fixed dataset. Abstraction can't add information that isn't in the data, as your own README says. Its value is more likely in efficiency, and that's testable.

- **Split the claim into separate, falsifiable predictions.** Self-abstraction should beat strong baselines on at least one of: IID error, out-of-distribution or compositional error, samples needed on a new task, or compute at a fixed error. If it gains nothing on all four, at matched budgets and with predictions written down in advance, the hypothesis is falsified.
- **Test whether abstraction itself matters with an ablation.** Run the identical pipeline with the abstraction and revision step turned off (that is, recursive features-first). Any gap between the two is the value of abstraction; comparing against a weak CNN doesn't measure it.
- **The efficiency idea is plausible and directly testable.** Plot accuracy against real inference FLOPs, memory or latency, compared with pruning, distillation and low-rank compression. At the moment your convolutions run densely, so fewer parameters doesn't mean fewer computations yet. Execute the factored or sparse form and measure it.
- **Where humans really win is transfer.** Train on some contexts and test on new combinations, such as unseen TF-availability vectors or held-out motif pairs. Count how many samples each method needs to reach a target error. Reusable abstractions should need far fewer, and a fixed-capacity CNN shouldn't manage it.
- **The "neurons are slow" point:** the brain's constraints are energy, wiring and latency, so reusing shared primitives saves spikes and connections. That supports the efficiency and transfer versions of your claim, not better IID accuracy given unlimited compute. Report results on that cost-versus-performance trade-off, not accuracy alone.

the counterarguments are constructive, can you formalise, does it reduce the # of computations, and help to generalise from few examples (where humans do well)
```

## 06 — time unknown

```text
OK, go on, formalise where needed
```

## 07 — time unknown

```text
OK, go on, formalise where needed
```

## 08 — time unknown

```text
OK, try to find the path forward
```

## 09 — time unknown

```text
OK, lets go back to the benchmarks and then to real seq to expression
```

## 10 — time unknown

```text
OK, go on, path seems clear. Sequences generally have matrix type low dimensional features (PWMs) with not that highly specifici positioning (so CNNs do well)
```

## 11 — time unknown

```text
the point is CNN failure to recover mechanisms, and overfitting, and computational expense
```

## 12 — time unknown

```text
other chatgpt instance stated this
is this the theoretical basis?
```

Image attached before the text; image bytes and filename unavailable. Its content is not reconstructed.

## 13 — time unknown

```text
OK, but is that true, I thought we were mostly concerned about path, not absolute detectability that has information theoretical bound
```

## 14 — time unknown

```text
yes, and overfitting to noise, and computational cost, and number of examples needed
```

## 15 — time unknown

```text
can we add these objectives to the repo, I want clearly written readme as we may not be able to solve everything with current models. But include current results also. Review also and see that the structure is good, and clearly separates identifiability from reachability, and the four objectives that are under the reachability. 

also, can we make a trap that prevents holistic learner from reaching the solution? adversarial examples are often helpful for communication
```

## 16 — time unknown

```text
but can you build bigger trap that stops the descent regardless from where it starts? or is that theoretically not possible. or make the thing go around in orbits?
```

## 17 — time unknown

```text
but something realistic, with high dimensional noise and low dimensional rare features?
```

## 18 — time unknown

```text
can it just be data leakage that causes the problem? like what Carl de Boer suggests? [https://www.biorxiv.org/content/10.1101/2025.01.22.634321v2](https://www.biorxiv.org/content/10.1101/2025.01.22.634321v2)
```

## 19 — 2026-12-18T08:38:30Z

```text
OK, try this, and add also data leakage to see how badly it damages the recovery of weak features. Please incorporate the hasfrag and injected leakage in some benchmarks. Review current state of the repo first
```

## 20 — 2026-12-18

```text
OK, can you also load the prompts to the repo from this chat, identifying chat, the dates and model and level used? Can you also load the prompts from the other chatgpt chats to the repo, if they are not already there. Some have run out of scope and I cannot work with them any longer
```
