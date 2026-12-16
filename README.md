# Self-abstracting networks and features-first learning

**Why:** improve independent prediction by recovering genuine low-dimensional computational rules, including rare particular mechanisms, instead of encoding high-dimensional sampling noise. Power-law feature importance is a central benchmark condition. Compression and search speed are secondary.

**What:** self-abstraction changes the computational graph through coordinated sharing, abstraction and particularisation; features-first discovers conditionally supported feature identities before jointly fitting their effects. Statistical memory and bottlenecked attention connect the two. Genuine systematic effects and supported exceptions must remain learnable. Correct abstraction can increase statistical power for further discovery.

**How:** compare against strong holistic, noise-adapted, constructive and multitask controls on identical IID data; test recursive discovery, reversible representation changes and independent evidence. The integrated architecture is still a hypothesis; present benchmarks do not establish general superiority or patentability.

## Organised workstreams

| Workstream | Start here | Original branch |
|---|---|---|
| Self-abstraction and structural learning | [workstreams/self_abstracting](workstreams/self_abstracting/README.md) | [grokking-testbed](https://github.com/jutaipal/self-abstracting-networks/tree/grokking-testbed) |
| Features-first and IID fog | [workstreams/features_first](workstreams/features_first/README.md) | [feature-abstraction-benchmark](https://github.com/jutaipal/self-abstracting-networks/tree/feature-abstraction-benchmark) |
| Statistical memory and attention | [workstreams/memory](workstreams/memory/README.md) | [feature-abstraction-benchmark](https://github.com/jutaipal/self-abstracting-networks/tree/feature-abstraction-benchmark) |
| Biological application | [workstreams/motifscan](workstreams/motifscan/README.md) | [motifscan-shoulder-pilot](https://github.com/jutaipal/self-abstracting-networks/tree/motifscan-shoulder-pilot) |

[Theory](docs/theory/README.md) · [Research synthesis and provenance](docs/research/README.md) · [Benchmark catalogue](benchmarks/README.md) · [Eight-slide AI/ML review](docs/ai_ml_review/README.md) · [Original archive](archive).

## Layout and reproduction

This integration branch groups actual source, analysis and result trees while preserving source-branch paths and history. Shared archive stored once. The motifscan workstream contains only its branch-specific additions. Original branches remain the reference for legacy run commands and external workflows; some scripts assume original root paths. `workstreams/memory` is an index to shared code, not a duplicate. The experiment catalogue is a first shared benchmark interface; no common executable learning package has been extracted yet.

Run `python tools/check_layout.py` to validate catalogue paths. For scientific reproduction, inspect each study's note and use a separate checkout (scripts may overwrite outputs). The original root [README](https://github.com/jutaipal/self-abstracting-networks/blob/main/README.md) describes branch history. [Provenance](docs/research/provenance.json) records exact source commits. The legacy SHA256SUMS is a historical snapshot, not an integration-wide checksum manifest.

Private research; license, ownership and IP review pending. No branch deletion or public release.
