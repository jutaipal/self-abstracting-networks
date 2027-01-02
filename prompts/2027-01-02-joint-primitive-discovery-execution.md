# Joint primitive discovery and execution

2 January 2027. Codex, GPT-6. Reasoning level unavailable.
Branch `optimal-wormhole-theory` after 119d1b880426871366def57db1a1492ce03083e3.
Previous prompt archive [joint removal comparison](2027-01-01-wave0-multiaxiom-comparison.md).

## User prompt verbatim

```text
OK, can you combine the two and derive in Lean4 which primitives to load for discovery and which to retain for execution, given a fixed compute budget and allowed error e? Test on independent real data and commit on the same branch.
```

## Research commits

- Pre-outcome registration `79147b2ff00b768248951f8dc14b6d381f80ac88`
- Early stations, compiler, exhaustive calibration `d4c9847efcaf27209ae7b08527525b7554818886`
- Lock independent live paths before scoring `bca6be679c96228e9f3a8910084056644f634b60`
- Exhaustive oracle `ad6d3479d857e2baef986327595c720264601249`
- Held-out evaluation `06d5798dd5d7a019503eb40f8bd22902ad96eeeb`
- Transfer limits in Lean, numerical replay and report `20f2113ff4c247e5008afedff7345c5c5f442d7c`
- Lean draft, pending tactic error, interpreter tests and corroboration `5b68284238ad00456ba556cbf73864ae3b761c55`

## Outstanding approval request

```text
Lean 4.16 rejected a tactic in my new proof. Your coding instructions ask for approval before corrections. May I replace it with a standard case split and resolve any further proof or benchmark errors in this new experiment, reporting them and rerunning the checks?
```
