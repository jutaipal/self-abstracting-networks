# SAN research objective, method and later theory

1 January 2027 · Jussi Taipale · OpenAI Codex (GPT-6) · Reasoning level unspecified

## Research context, verbatim excerpt

```text
The idea was grounded in the practice, we have been working since 2003 to solve the gene regulatory code, and there was a mismatch between our biopysical measurements and end to end learned CNN type models, and that motivated the work. So I wanted SC, but needed ASA to make it (I did not know the names or the details, just intuition)
```

## Field context, verbatim

```text
the difficulty to integrate is well known in the field.
```

## Attribution request, verbatim excerpt

```text
OK, can you update the attribution set accordingly and commit? Make clear that SC was the original objective, ASA the means, and the mathematical understanding came later.
```

## Interpretation

This is a retrospective account of the research programme. The date 2003 refers to work on the gene regulatory code. The labels SC and ASA describe the earlier aims in later terminology. The original prompts for the named software and the subsequent formal results have separate records.

Research branch `san-attribution-audit` from [f30d7c89](https://github.com/jutaipal/self-abstracting-networks/tree/f30d7c892612ca6d247d45bea986385c0725d10b/benchmarks/attribution).

## Verification requests, verbatim

```text
it could be claude, some chat records were lost, look at the commits, claude tends to add itself as author to the repo
```

```text
OK, ask specifically from Antigravity
```

## Antigravity report relayed by Taipale on 1 January 2027

Antigravity identified session `52369521-981c-41cd-83f7-2a4eb6c1c113` running Gemini `gemini-4-neon-high`. It reported direct writes to the ASA package, documentation and benchmarks from 00:26:11 to 01:02:38 UTC on 28 December 2026. It identified step 223 as a direct Git commit at 01:03:20 UTC, producing [7fdb581b](https://github.com/jutaipal/self-abstracting-networks/commit/7fdb581b224987765bfa9db109ca3d4eada1715b), and ruled out a ZIP import for this build. It also identified the two follow-up commits `9776ac37` and `40c6272b`.

This is a summary of Antigravity’s account of the local tool log. The public [origin archive](https://github.com/jutaipal/self-abstracting-networks/blob/3340838602a85ea837ba59c314424e4791b3dace/docs/prompt_archives/priority_1_adversarial_self_abstractor.md#L683) and its [second copy](https://github.com/jutaipal/self-abstracting-networks/blob/d5a46c86b5b3bda3e9a015f4900e351f72fc6ac5/signed_recursive_autoseed/prompt_archives/priority_1_adversarial_self_abstractor.md#L683) identify the model and contain 85 user prompts. The archives omit the individual tool calls.

## Research commits

- [Commit metadata](https://github.com/jutaipal/self-abstracting-networks/commit/edfba3ee8b53e4da9ba90363f99e781a5f6fab2e) for the ASA directory and comparison sessions.
- [Attribution set, sources and replay](https://github.com/jutaipal/self-abstracting-networks/tree/2558dbfb6e0a952b9161ee0f1ddb5dd986d2564f/benchmarks/attribution) on `san-attribution-audit` at `2558dbfb6e0a952b9161ee0f1ddb5dd986d2564f`. The programme records distinguish the original objective, method and subsequent mathematics. The implementation record credits Gemini in Antigravity, with Claude’s review recorded separately.
