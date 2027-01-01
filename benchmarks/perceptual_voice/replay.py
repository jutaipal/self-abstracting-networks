"""Re-run the historical decisions with fresh packets from the pinned singer checkout."""
import argparse
from dataclasses import asdict
from hashlib import sha256
import json
from pathlib import Path

from san.hasa import DetailPacket, backtrack_perceptual
from signed_recursive_autoseed.reversible_voice.human.cycles import (
    Packet, RANKS, analysis, encode, keep_detail, restore)
from signed_recursive_autoseed.reversible_voice.human.edit import HERE, sources

# LISTENING.md describes these three takes only, in descending rank.
HEARD = {"_-a-c3-2.wav", "_-a-c3-4.wav", "_-i-c3-2.wav"}
RECORD = "5709d4b19fc360c569960d62974c787d61262ace57e76f20ca3aad3ca9643386"


def run(root):
    if sha256((HERE / "LISTENING.md").read_bytes()).hexdigest() != RECORD:
        raise ValueError("listening record changed")
    rows = {}
    for takes in sources(root).values():
        for name, x in takes:
            model = analysis(x)
            raw = x.astype("<i2").tobytes()

            def ladder():
                for rank in RANKS:
                    blob = encode(model, rank)
                    yield DetailPacket(str(rank), blob, keep_detail(x, blob))

            def recover(blob, detail):
                return restore(blob, detail).astype("<i2").tobytes()

            def recorded_vote(blob):
                if name in HEARD:
                    return {24: True, 8: True, 3: False}.get(Packet.load(blob).rank)
                return None

            def decide(vote, cap=None):
                return backtrack_perceptual(
                    raw, ladder(), restore=recover, listen=vote, max_archive_bytes=cap,
                    invariants={"duration": lambda b: len(Packet.load(b).render()) == len(x)})

            result = decide(recorded_vote)
            pick = result.selected
            if pick is not None and recover(pick.payload, pick.detail) != raw:
                raise AssertionError("rollback mismatch")
            row = dict(original_bytes=len(raw), selected=pick.level if pick else "original",
                       trace=[asdict(d) for d in result.trace])
            if name in HEARD:
                ablated = decide(lambda b: True)
                capped = decide(recorded_vote, len(raw))
                row["no_listener"] = [asdict(d) for d in ablated.trace]
                row["archive_capped_at_pcm"] = [asdict(d) for d in capped.trace]
            rows[name] = row
    if not HEARD <= rows.keys():
        raise AssertionError("missing example")
    return rows


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("root", type=Path, help="directory containing box/")
    print(json.dumps(run(parser.parse_args().root), indent=2, sort_keys=True))
