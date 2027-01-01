# Critical review of SAN and the cited repositories (27 December 2026)

Claude session, Europe/London. Times come from the session's own message headers
and are accurate to the minute. The session began on Opus 5.6 and was switched to
Opus 5; reasoning effort was never exposed to the assistant and is recorded as
unknown. Machine-readable record: [prompts.json](prompts.json).

Three user messages, in order.

1. **10:19** — "can you critically review the self-abstracting-networks repo and the
   ones cited there to see if we have made meaningful progress over known prior work,
   and list the 3 biggest practical and theoretical advances in order of importance,
   if you find any worth mentioning. Think also if combining some approaches tried has
   potential. Also 2-3 bullet points there, keep the text short, so bullet points with
   2-3 sentences. what and why, if you know or have intuition about why. but success
   beats explanation"

2. **10:31** — "did you review the whole thing, or got stuck in particular branch and
   gave up looking at the others or flagship?"

3. **10:36** — "OK read the full stuff and comment"

## What this session was

A review, prior-art and verification session. It produced no mechanism, experiment,
benchmark or code for the repository. Prompt 2 is a coverage challenge: the first
review had read four result documents out of the then 115 branches and had missed
`flagship`, which the assistant conceded before prompt 3.

## What it is not

It is **not** a contributor to
[7fdb581b](https://github.com/jutaipal/self-abstracting-networks/commit/7fdb581b224987765bfa9db109ca3d4eada1715b)
(Adversarial Self-Abstractor, 28 December 2026 01:03 UTC). The six prompts preserved
in that commit's `adversarial_self_abstractor/PROMPTS.md` are the user's own and carry
the generator, discriminator, revision and experiment-design requests; no content of
this session appears in them or in that commit. The 14-hour interval does not by
itself establish influence, and none was found.

## Excluded

One later user message, of 1 January 2027, is deliberately excluded at its author's
request: it was a provenance-recovery instruction, not research material.
