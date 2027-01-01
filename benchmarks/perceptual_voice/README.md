# H-ASA backtracks when a listener rejects a simpler state

1 January 2027 · [API and tests](https://github.com/jutaipal/self-abstracting-networks/commit/fe3d5a5beeedf39853c5638ab21d55c864dbfd52) · [Code](replay.py) · [All decisions](replay.json) · [urHASA intervention study](https://github.com/jutaipal/self-abstracting-networks/tree/urHASA/benchmarks/urhasa/voice)

The opt-in controller lives in [san.hasa](../../san/hasa/perceptual.py). Use it when an adapter already knows how to order reductions and restore their missing detail. The H-ASA orchestrator, the general numerical abstraction code and Vela's defaults are unchanged.

```python
from san.hasa import DetailPacket, backtrack_perceptual

def reduce_voice(pcm, encode_ladder, restore_bytes, listener, same_duration):
    candidates = (DetailPacket(str(rank), packed, detail)
                  for rank, packed, detail in encode_ladder(pcm))
    decision = backtrack_perceptual(
        pcm, candidates, restore=restore_bytes, listen=listener,
        invariants={"duration": same_duration})
    return decision.selected, decision.trace
```

Pass immutable bytes. The listener and each invariant receive only the editable packet and return True, False or None. Supply a renderer in the listener closure. Only an explicit True passes. A failed restoration, failed invariant, missing vote, perceptual veto, nondecreasing live size or archive cap violation stops the ladder. The returned packet is the last accepted one. With no accepted packet, keep the caller's original. Codec and judge exceptions propagate. To restore, call the same restore function on the selected payload and detail. Keep the correction away from lossy playback and editing.

This policy searches an ordered prefix. A cap can stop it before a later feasible packet. It does not optimize globally over a nonmonotone ladder. The cap covers the packet and its correction, excluding working memory and the source.

## Check against an existing listening record

Rebuild fresh packets for 20 isolated C3 vowels from one singer. Replay the [original model listening notes](https://github.com/jutaipal/self-abstracting-networks/blob/9ffc540dda6218e63f6bd28ceeaf0567703a47e0/signed_recursive_autoseed/reversible_voice/human/LISTENING.md). Treat the two reported consistency checks as the same 24 and 8 pass, 3 fail sequence as A take 2. This transcription tests the controller. It supplies no independent perceptual evidence.

| Recorded take | PCM bytes | Accepted packet | With correction | First veto |
|---|---:|---:|---:|---:|
| A take 2 | 108,670 | 19,981 | 117,017 | 3 |
| A take 4 | 111,982 | 20,258 | 124,333 | 3 |
| I take 2 | 100,320 | 20,152 | 106,814 | 3 |

The expected and observed stopping rank was 8 on all three. Each restored the source sample for sample. Without listening, duration and exact restoration alone let all three reach the static pulse at rank 0. Capping archive bytes at PCM size rejected rank 24 immediately for all three. The 17 unreviewed takes kept the original. The small packet size describes editing cost only. All three exact archives exceeded the PCM size.

## Reproduce

Use the [singer checkout](https://github.com/jutaipal/self-abstracting-networks/tree/9ffc540dda6218e63f6bd28ceeaf0567703a47e0) at `$SINGER` and [Vocobox](https://github.com/vocobox/human-voice-dataset/tree/77248fc69fd93c40a69d49c0cade4144c5d7a9f4) at `$DATA/box`. Source checksums and the listening record digest are checked. The inputs remain in those checkouts. Run from this branch root. Python 3.12.16, NumPy 2.3.5, SciPy 1.17.0, single CPU thread, no random sampling. Repeated runs gave byte-identical JSON in this environment. Numerical libraries can affect encoding sizes.

```sh
nohup python -m unittest discover -s tests -p test_perceptual.py > gate.log 2>&1
nohup env PYTHONPATH="$PWD:$SINGER" OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 \
  python benchmarks/perceptual_voice/replay.py "$DATA" > replay.json 2> replay.log
cmp replay.json benchmarks/perceptual_voice/replay.json
```

## Open question

**Goal** — Select the last natural state for a new singer.

**Where I stopped** — Three existing unblinded model judgments and no independent listeners.

**Clues toward a solution** — Sample-perfect restoration and fixed duration both let the static pulse through. They cannot replace listening.

**Likely unlock** — Collect randomized, level-matched listener comparisons by singer. Validate a replacement judge on unseen singers before using it to fill missing votes.
