# Unified four-cell VEP & GAME benchmarks (vep-game-benchmarks)

Four verbatim user prompts from an Antigravity session on 2026-12-23 (19:18–19:42 UTC; raw metadata timestamps `-08:00`). Verbatim; no reconstructed text or metadata.

| Field | Value |
|---|---|
| Prompt records | 4 |
| Recorded timestamps | 4 |
| Marked fragments | 0 |
| Research branch | `vep-game-benchmarks` |
| Base | `feature-keeping` at `50bab8f536496593cf162f720783c73ee625b64e` + cherry-picked `variant-clutter-evaluation` docs (`52622e8`, `64dc855`) |
| Assistant | Antigravity |
| Model variant | Not reported |
| Reasoning effort | Not reported |

## Associated work

Built the unified four-cell VEP + GAME benchmark suite (`benchmarks/vep_game/`) separating total-sequence scoring from 1-bp sequence-variant scoring at both total and feature/mechanism levels across all three tiers (synthetic `PWM500-VEP` independent & collinear, quantitative feature-kept Sahu & DREAM, and raw experimental Sahu & DREAM), verified for exact native vs. live localhost GAME HTTP equivalence (`max_diff == 0.0`), without implementing new models.

| Commit | Content |
|---|---|
| `52622e8` | Cherry-pick variant-effect noise-clutter requirements into `AGENTS.md` |
| `64dc855` | Cherry-pick variant-effect reliability note into `README.md` |
| `7995f67` | Unified four-cell schema, pure-NumPy metrics engine, Native/GAME evaluator, and Apptainer definition |
| `2705248` | Tier 1–3 builders (`PWM500-VEP`, quantitative feature-kept Sahu/DREAM, raw experimental Sahu/DREAM) |
| `35e0b63` | 3-tier verification suite, native/GAME equivalence log, and protocol README |
