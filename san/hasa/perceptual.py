"""Opt-in H-ASA backtracking for an ordered ladder of independently decodable states."""
from __future__ import annotations

from dataclasses import dataclass
from typing import Callable, Iterable, Mapping

Restore = Callable[[bytes, bytes], bytes]
Check = Callable[[bytes], bool | None]


@dataclass(frozen=True)
class DetailPacket:
    """Only payload is available to the listener or downstream editor."""
    level: str
    payload: bytes
    detail: bytes

    def __post_init__(self):
        if not isinstance(self.level, str) or not self.level or self.level == "original":
            raise ValueError("supply a distinct nonempty level name other than 'original'")
        if type(self.payload) is not bytes or type(self.detail) is not bytes:
            raise TypeError("immutable payload and detail bytes required")

    @property
    def archive_bytes(self) -> int:
        return len(self.payload) + len(self.detail)


@dataclass(frozen=True)
class Decision:
    level: str
    live_bytes: int
    archive_bytes: int
    outcome: str


@dataclass(frozen=True)
class PerceptualResult:
    selected: DetailPacket | None
    trace: tuple[Decision, ...]


def backtrack_perceptual(original: bytes, candidates: Iterable[DetailPacket], *,
                          restore: Restore, listen: Check,
                          invariants: Mapping[str, Check] | None = None,
                          max_archive_bytes: int | None = None) -> PerceptualResult:
    """Keep the last passing packet. Stop consuming the ladder at the first failure.

    The original is the fallback (selected=None). The optional storage bound
    covers each proposed packet plus its correction. It excludes the caller's
    original and temporary evaluation memory. Every check must explicitly pass.
    Exceptions from the codec or evaluators propagate to the caller.
    """
    if type(original) is not bytes or not original:
        raise ValueError("nonempty original bytes required")
    if max_archive_bytes is not None and (
            type(max_archive_bytes) is not int or max_archive_bytes < 0):
        raise ValueError("archive limit must be a nonnegative integer")
    checks = tuple((invariants or {}).items())
    if any(not isinstance(k, str) or not k or k == "perception" for k, _ in checks):
        raise ValueError("invalid or reserved invariant name")
    trace = []
    names = set()
    accepted = None
    size = len(original)
    for packet in candidates:
        if packet.level in names:
            raise ValueError("duplicate level")
        names.add(packet.level)
        live = len(packet.payload)
        total = packet.archive_bytes
        if live >= size:
            outcome = "no reduction"
        elif max_archive_bytes is not None and total > max_archive_bytes:
            outcome = "archive limit"
        else:
            recovered = restore(packet.payload, packet.detail)
            if type(recovered) is not bytes or recovered != original:
                outcome = "restoration mismatch"
            else:
                outcome = "accepted"
                for name, check in (*checks, ("perception", listen)):
                    passed = check(packet.payload)
                    if passed is None:
                        outcome = "missing " + name
                        break
                    if type(passed) is not bool:
                        raise TypeError("checks must return bool or None")
                    if not passed:
                        outcome = "failed " + name
                        break
        trace.append(Decision(packet.level, live, total, outcome))
        if outcome != "accepted":
            break
        accepted, size = packet, live
    return PerceptualResult(accepted, tuple(trace))
