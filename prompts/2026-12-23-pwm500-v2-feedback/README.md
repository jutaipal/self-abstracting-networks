# PWM500 v2 detector-gradient feedback (pwm500-v2-feedback)

One prompt record, transcribed verbatim live from an Antigravity session on 2026-12-23 at 18:25 UTC (`2026-12-23T10:25:47-08:00` in session metadata). Verbatim; no reconstructed text or metadata.

| Field | Value |
|---|---|
| Prompt records | 1 |
| Recorded timestamps | 1 |
| Marked fragments | 0 |
| Research branch | `pwm500-v2-feedback` |
| Base | `feature-keeping` at `50bab8f536496593cf162f720783c73ee625b64e` |
| Assistant | Antigravity |
| Model variant | Not reported |
| Reasoning effort | Not reported |

## Associated work

Implemented the six-arm PWM500 v2 detector-gradient feedback experiment under `benchmarks/pwm500/v2/feedback/` while preserving `main` and all existing `benchmarks/pwm500/v2/` files untouched. Commits on `pwm500-v2-feedback`, in order:

| Commit | Content |
|---|---|
| `b672056` | Reversible matrix feedback operator (`feedback_op.py`) |
| `b339408` | Resumable deterministic trainer and matched-specificity readouts (`trainer.py`, `readout.py`) |
| `7469445` | Six-arm RTX 3060 runner, verifier, and launcher (`runner.py`, `audit.py`, `launch.sh`) |
| `54cbcf7` | Correctness tests, audited 12-fit CPU smoke artifacts, and protocol README |

At the time of recording, only correctness checks and the 12-fit CPU smoke preflight were executed; the 192-fit RTX 3060 trial has not been run and no empirical advantage is claimed.
