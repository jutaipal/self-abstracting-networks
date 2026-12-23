# Slow neurons, wiring cost and lateral connections (`latency-lateral-pilot`)

Three verbatim user prompts from a Claude app session on 2026-12-23. Times are from the session's message headers, to the minute.

| Field | Value |
|---|---|
| Prompt records | 3 |
| Research branch | `latency-lateral-pilot` |
| Base | `main` at `de80cde431746abb20ec38475cdeb855c151ae24` |
| Assistant | Claude Opus 5.6 |
| Reasoning effort | Not reported |

| Commit | Content |
|---|---|
| `9cee90f` | Hebbian protocol, code and analysis, before the runs |
| `d96480f` | Both pilots with all results, including negative ones |
| `097c889` | Attribution wording |

Track 2 (PWM500) remains pending.

## 01 — 2026-12-23T22:30Z

```text
can you review this repo
https://github.com/jutaipal/self-abstracting-networks
I want to investigate one possibility, that natural neural networks are good at self-abstracting because the neurons are slow, so shorter paths win. is there an equivalent in anns?
```

## 02 — 2026-12-23T22:33Z

```text
OK, consider also lateral effects, as in natural neurons, would weak connections within layer help in self-abstraction?
```

## 03 — 2026-12-23T23:28Z

```text
OK, try that, and commit, we should have negative results also in the repo
```
