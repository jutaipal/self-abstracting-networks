# PWM500 v2 feedback, full stage on ai-gpu (`pwm500-v2-feedback-results`)

Eleven verbatim user prompts from a Claude app session on 2026-12-24, continuing the
2026-12-23 latency/lateral session. Times from the message headers, to the minute.

| Field | Value |
|---|---|
| Prompt records | 11 |
| Research branch | `pwm500-v2-feedback-results` |
| Base | `pwm500-v2-feedback` at `54cbcf7` |
| Assistant | Claude Opus 5.6, then Opus 5 from 01:12 |
| Reasoning effort | Not reported |
| Compute | User's own machine `ai-gpu`, RTX 3060, via a shared folder |

Most of the middle prompts concern freeing disk space, which blocked the run: the `full`
stage needs ~100 GB and the drive had 58 GB free. Prompt 10 is a correction — Claude had
tried to scan the drive from inside the shared folder when the files were outside it and
the user had twice asked for commands to run themselves.

Outcome: 192/192 fits completed, audit VERIFIED, primary endpoint at floor for all six
arms. See `benchmarks/pwm500/v2/feedback/results_full/RESULTS.md` on the research branch.

## 01 — 2026-12-24T00:04Z

```text
Use the folder claude-science on my computer ai-gpu.
```

## 02 — 2026-12-24T01:12Z

```text
if there is space, run the 8 hour one
```

## 03 — 2026-12-24T01:19Z

```text
yes, can you find the biggest folder, give me command
```

## 04 — 2026-12-24T01:21Z

```text
give me command to list from the server side, outside the container. hopefully you cannot see the files from inside
```

## 05 — 2026-12-24T01:24Z

```text
I have copies of pdb and uniref
[directory listing of ~/RoseTTAFold2NA pasted]
can we delete?
```

## 06 — 2026-12-24T01:25Z

```text
can we find other offenders on the drive?
```

## 07 — 2026-12-24T01:25Z

```text
commands please, you are in a sandbox
```

## 08 — 2026-12-24T01:27Z

```text
can we try the find to find folders with more than 5G?
```

## 09 — 2026-12-24T01:27Z

```text
please just give me command
```

## 10 — 2026-12-24T01:29Z

```text
why do you keep trying to solve the problem from the sandbox, when it is clear the files are outside and you should not have access
```

## 11 — 2026-12-24T01:30Z

```text
it looks like some pwm500 trials etc, but we should now have enough space, can we just try the run. But lets have a plan to manage the drive also later then
```
