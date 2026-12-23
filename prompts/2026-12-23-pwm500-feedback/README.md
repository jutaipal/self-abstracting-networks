# PWM500 detector-gradient feedback

One prompt record, transcribed live from a Claude session on 2026-12-23 at 17:29 UTC
(timezone Europe/London, UTC+00:00). Verbatim; no recovered or reconstructed text.

| Field | Value |
|---|---|
| Prompt records | 1 |
| Recorded timestamps | 1 |
| Marked fragments | 0 |
| Research branch | `pwm500-feedback-gradients` |
| Base | `feature-keeping` at `50bab8f` |
| Model | Claude Opus 5 (`claude-opus-5`) |
| Reasoning effort | Not reported |

The session reported itself as Opus 5.6 in its opening product information and as
Opus 5 in a later environment update. The record keeps the explicit model id and
leaves the discrepancy unresolved rather than reconstructing it. Reasoning effort was
never reported and is recorded as unknown.

## Associated work

The single instruction asked for the experiment sketched in
`benchmarks/pwm500/v2/FEEDBACK_HANDOFF.md` to be implemented on a research branch:
six arms over the PWM500 v2 power-law panel, reversible matrix suppression of already
explained detector-gradient directions, a correctness test, and a resumable runner for
an RTX 3060, without escalating compute. Commits, in order:

| Commit | Content |
|---|---|
| `1087828` | Reversible bounded feedback operator |
| `c29b681` | Resumable training loop applying it between backward and step |
| `546fa1c` | Six-arm runner and audit |
| `1fcf728` | Correctness and runner checks with logs |
| `9ff39b5` | Protocol, arms, endpoint and limitations |

These prompts record research intent and instructions, not verification of scientific
claims. At the time of writing the comparison had not been run and no result was
claimed; only the mechanism was tested.
