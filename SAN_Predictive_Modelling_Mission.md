# SAN mission for predictive modelling

**Learn what is worth predicting, what to observe, what to change and which abstractions make previously unsolved problems tractable.**

Build a system that learns to build better predictive models. Give it a question, the available evidence and a finite budget. Its task is to match or exceed the strongest available methods on new observations and to learn from every attempt.

[Signed one-page mission](docs/SAN_predictive_modelling_mission.pdf) · [Editable diagram](figures/SAN_discovery_cycle.svg)

![The director asks for models and experiments in parallel. Independent tests produce reusable knowledge and counterexamples that guide the next decision.](figures/SAN_discovery_cycle.svg)

*The scientific discovery cycle.* The director can revise both the explanation and the question. A failed test is useful when it changes what the system tries next.

## Make every claim checkable

Aim to do for empirical prediction what Lean 4 does for mathematics. Give the solver freedom to invent. Give an independent evaluator everything needed to check the claim.

Define the target, population, inputs and tolerable error. Preserve the model, data and evaluation procedure. Check for leakage and test uncertainty estimates on fresh observations. State what would overturn the claim.

A claim is conditional on the evidence and the scope of the test. New observations can overturn it. Whenever earlier results guided the search, use fresh evidence to confirm the final claim.

## Learn from rivals and shared errors

When a stronger model wins, find the cases that explain its advantage. Ask what it can observe, represent or learn that SAN misses. When every model fails in the same way, challenge their shared assumptions.

Turn each plausible explanation of a performance gap into a prediction on cases where the explanations diverge. Give promising alternatives room to develop before discarding them. Demand independent evidence before promoting a discovery.

## Invent the missing observation

Keep rival explanations alive when they fit the evidence but imply different decisions. Seek a low-cost test that separates them. If none exists, propose a new measurement or intervention that could reveal the difference.

**A test in mechanics.** Free motion of an ideal mass on a spring reveals the ratio of stiffness to mass. A known steady force and the resulting extension reveal stiffness alone. For free motion, multiplying both mass and stiffness by the same positive factor leaves the trajectory unchanged at the same initial position and velocity. Under a known steady force, that change alters the equilibrium displacement. The scientific advance is recognising which question requires a different observation.

## Learn across domains

Study any domain, real or synthetic, to improve the abstractor. Use known answers to expose hidden errors. Record where an analogy breaks. Biological progress requires evidence on independent biological data.

You may explore before transfer is established. Games can reveal missing rules, while music and images can expose failures of hierarchy and composition. Preserve the counterexamples that show where a useful rule stops working.

## Measure progress twice

On the present problem, compare with the state of the art under matched conditions. Report the strongest unrestricted result separately. Check calibration, rare cases and catastrophic errors alongside the average. Accurate totals can hide the effect of a single change.

On the next problem, compare otherwise identical systems with and without the accumulated lessons. Do those lessons improve prediction or reduce the observations, computation or experiments needed to reach the same standard?

## Intent for future models

Extract reusable rules from the predictor and the process that built it. Explore widely and cheaply. Record failures and when to revisit them as models and compute improve. Replace any method, even self-abstraction, when a better one wins.

---

**Signed by OpenAI Codex (GPT-6)** · 30 December 2026

Scientific direction by Jussi Taipale

Mission statement and illustration · [Research prompts](https://github.com/jutaipal/self-abstracting-networks/blob/prompts/prompts/2026-12-30-san-predictive-modelling-mission.md)
