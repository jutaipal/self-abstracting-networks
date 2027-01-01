"""Clean Separation of Composition (Symbolic Score + Lyrics) vs. Presentation (DSP Renderer)
for HyperTone Studio — including first-class early support for Singing Voices!

Exports:
  1. `SymbolicScore` & `NoteEvent` (pure symbolic representation: beats, MIDI pitches,
     velocities, articulations, lyrics, vowels, breath pauses — ZERO audio DSP coupling!).
  2. `export_midi(path)` — Pure-Python Standard MIDI File (Format 1, multi-track) with
     embedded MIDI Meta Lyric Events (`0xFF 0x05`) on the dedicated Vocal track so the
     exact score drops straight into Synthesizer V, ACE Studio, DiffSinger, Logic, or MuseScore!
  3. `export_singer_manifest(path)` — Structured JSON timeline (`start_s`, `dur_s`, `midi`,
     `lyric`, `vowel`, `register`, `breath_after`) ready for any neural singing-voice backend.
  4. `synth_vocal_formant_note(...)` — Built-in pure-NumPy wordless formant vocalise preview
     (`oo / oh / ah / eh`) for atmospheric choir & solo vocalise without uncanny consonant artifacts.
"""
from __future__ import annotations

import json
import math
import struct
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence, Tuple

import numpy as np

SR = 44100


# ==============================================================================
# 1. PURE SYMBOLIC COMPOSITION LAYER (ZERO AUDIO / DSP DEPENDENCIES!)
# ==============================================================================
@dataclass
class NoteEvent:
    """Single symbolic musical event decoupled from audio synthesis."""
    track: str                        # "cello" | "vocal" | "harp" | "bells" | "organ" | "strings" | "pad" | "bass" | "perc"
    start_beat: float
    dur_beats: float
    midi: float                       # MIDI pitch (or drum code for "perc")
    velocity: float = 0.75            # [0, 1]
    pan: float = 0.0                  # [-1, +1]
    articulation: str = "legato"      # "legato" | "spiccato" | "pluck" | "swell" | "kick" | "rim" | "snare" | "hat" | "crash"
    bend_to: Optional[float] = None
    # Early Singer / Vocal Track metadata (ignored by instrumental tracks!)
    lyric: Optional[str] = None       # e.g., "Light", "gold", "shared"
    vowel: str = "ah"                 # "ah" | "oh" | "oo" | "eh" | "mm"
    breath_after: bool = False
    # Optional presentation hints (timbral shade, not pitch)
    darkness: float = 0.0             # [0, 1]
    vibrato_cents: float = 14.0       # musical vibrato depth in cents
    meta: Dict[str, Any] = field(default_factory=dict)


@dataclass
class SymbolicScore:
    """Complete, renderer-agnostic musical composition with multi-track events & vocal lyrics."""
    title: str
    subtitle: str
    bpm: float
    key_signature: str
    total_beats: float
    tail_s: float = 2.5
    acts: List[Dict[str, Any]] = field(default_factory=list)
    events: List[NoteEvent] = field(default_factory=list)
    credits: List[str] = field(default_factory=list)
    blueprint_summary: Dict[str, Any] = field(default_factory=dict)

    @property
    def beat_s(self) -> float:
        return 60.0 / float(self.bpm)

    @property
    def total_s(self) -> float:
        return float(self.total_beats) * self.beat_s + float(self.tail_s)

    def add(self, ev: NoteEvent) -> None:
        self.events.append(ev)

    def tracks(self) -> List[str]:
        seen: List[str] = []
        for e in self.events:
            if e.track not in seen:
                seen.append(e.track)
        return seen

    def vocal_events(self) -> List[NoteEvent]:
        return sorted([e for e in self.events if e.track == "vocal"], key=lambda x: x.start_beat)

    # ------------------------------------------------------------------
    # EXPORT 1: Standard Multi-Track MIDI (Format 1) WITH 0xFF 0x05 LYRICS!
    # ------------------------------------------------------------------
    def export_midi(self, path: str | Path, *, tpq: int = 480) -> Path:
        out_path = Path(path)
        out_path.parent.mkdir(parents=True, exist_ok=True)

        def vlq(n: int) -> bytes:
            n = max(0, int(n))
            buf = [n & 0x7F]
            n >>= 7
            while n:
                buf.append((n & 0x7F) | 0x80)
                n >>= 7
            return bytes(reversed(buf))

        def meta_ev(mtype: int, payload: bytes) -> bytes:
            return bytes([0xFF, mtype]) + vlq(len(payload)) + payload

        def build_track_chunk(raw_events: List[Tuple[int, int, bytes]]) -> bytes:
            # Sort by (tick, priority)
            raw_events.sort(key=lambda x: (x[0], x[1]))
            body = bytearray()
            last_tick = 0
            for tick, _, msg in raw_events:
                dt = max(0, tick - last_tick)
                body.extend(vlq(dt))
                body.extend(msg)
                last_tick = tick
            body.extend(vlq(0))
            body.extend(meta_ev(0x2F, b""))  # End of Track
            return b"MTrk" + struct.pack(">I", len(body)) + bytes(body)

        # Track 0: Tempo & Title Meta Track
        us_per_beat = int(round(60_000_000.0 / float(self.bpm)))
        t0_evs: List[Tuple[int, int, bytes]] = [
            (0, 0, meta_ev(0x03, self.title.encode("utf-8"))),
            (0, 1, meta_ev(0x51, struct.pack(">I", us_per_beat)[1:])),
            (0, 2, meta_ev(0x58, bytes([4, 2, 24, 8]))),  # 4/4 time
        ]
        for act in self.acts:
            tick_a = int(round(float(act["start_beat"]) * tpq))
            t0_evs.append((tick_a, 3, meta_ev(0x06, str(act["name"]).encode("utf-8"))))  # Marker

        track_chunks = [build_track_chunk(t0_evs)]

        # GM Program map for DAW / Neural Singer import
        track_cfg = {
            "cello":   (0, 42, "Solo Cello"),
            "vocal":   (1, 52, "Lead Vocal / Singer"),
            "harp":    (2, 46, "Concert Harp"),
            "bells":   (3, 14, "Crystal Bells"),
            "organ":   (4, 19, "Cathedral Organ"),
            "strings": (5, 48, "Chamber Strings"),
            "pad":     (6, 89, "Hypersphere Halo"),
            "bass":    (7, 43, "Contrabass"),
            "perc":    (9, 0,  "Percussion"),
        }
        drum_note_map = {"kick": 36, "rim": 37, "snare": 38, "ghost_snare": 40, "hat": 42, "crash": 49}

        for tname in self.tracks():
            ch, prog, label = track_cfg.get(tname, (8, 0, tname))
            evs: List[Tuple[int, int, bytes]] = [
                (0, 0, meta_ev(0x03, label.encode("utf-8"))),
            ]
            if ch != 9:
                evs.append((0, 1, bytes([0xC0 | ch, prog])))
            for ev in self.events:
                if ev.track != tname:
                    continue
                t_on = int(round(ev.start_beat * tpq))
                t_off = max(t_on + 12, int(round((ev.start_beat + ev.dur_beats) * tpq)))
                vel_i = max(1, min(127, int(round(ev.velocity * 115))))
                if tname == "perc":
                    note_i = drum_note_map.get(ev.articulation, 36)
                else:
                    note_i = max(12, min(120, int(round(ev.midi))))
                if ev.lyric:
                    evs.append((t_on, 2, meta_ev(0x05, ev.lyric.encode("utf-8"))))  # Standard MIDI Lyric Event!
                evs.append((t_on, 4, bytes([0x90 | ch, note_i, vel_i])))
                evs.append((t_off, 3, bytes([0x80 | ch, note_i, 0])))
            track_chunks.append(build_track_chunk(evs))

        header = b"MThd" + struct.pack(">IHHH", 6, 1, len(track_chunks), tpq)
        out_path.write_bytes(header + b"".join(track_chunks))
        return out_path

    # ------------------------------------------------------------------
    # EXPORT 2: Neural Singer Manifest JSON (DiffSinger / SynthV / ACE Ready!)
    # ------------------------------------------------------------------
    def export_singer_manifest(self, path: str | Path) -> Path:
        out_path = Path(path)
        out_path.parent.mkdir(parents=True, exist_ok=True)
        bs = self.beat_s
        notes_out = []
        for ev in self.vocal_events():
            reg = "chest" if ev.midi < 62 else ("mix" if ev.midi < 72 else "head")
            notes_out.append({
                "start_beat": round(ev.start_beat, 4),
                "dur_beats": round(ev.dur_beats, 4),
                "start_s": round(ev.start_beat * bs, 4),
                "dur_s": round(ev.dur_beats * bs, 4),
                "midi": round(float(ev.midi), 2),
                "bend_to": None if ev.bend_to is None else round(float(ev.bend_to), 2),
                "velocity": round(float(ev.velocity), 3),
                "lyric": ev.lyric or "",
                "vowel": ev.vowel,
                "register": reg,
                "vibrato_cents": round(float(ev.vibrato_cents), 1),
                "breath_after": bool(ev.breath_after),
            })
        payload = {
            "schema_version": "hypertone-singer-manifest-1.0",
            "title": self.title,
            "bpm": self.bpm,
            "key_signature": self.key_signature,
            "duration_s": round(self.total_s, 2),
            "compatible_backends": [
                "Synthesizer V (import paired .mid with 0xFF 0x05 lyric events)",
                "ACE Studio / DiffSinger (consume timed midi + lyric + vowel + breath_after)",
                "HyperTone Built-in Formant Vocalise Preview (wordless oo/oh/ah/eh choir/solo)",
            ],
            "vocal_note_count": len(notes_out),
            "full_lyrics_text": " ".join(n["lyric"] for n in notes_out if n["lyric"]),
            "notes": notes_out,
        }
        out_path.write_text(json.dumps(payload, indent=2), encoding="utf-8")
        return out_path


# ==============================================================================
# 2. BUILT-IN EARLY SINGER PREVIEW (PURE-NUMPY FORMANT VOCALISE — ZERO ROBOTICS!)
# ==============================================================================
# Authentic soprano/alto vocal-tract formant centers (F1, F2, F3 Hz) & bandwidths
_VOWEL_FORMANTS: Dict[str, List[Tuple[float, float, float]]] = {
    # vowel: [(center_hz, bw_oct, gain), ...]
    "oo": [(310.0, 0.24, 1.00), (760.0, 0.28, 0.52), (2450.0, 0.30, 0.16)],
    "oh": [(450.0, 0.24, 1.00), (880.0, 0.26, 0.65), (2550.0, 0.30, 0.22)],
    "ah": [(680.0, 0.25, 1.00), (1180.0, 0.26, 0.78), (2750.0, 0.30, 0.32)],
    "eh": [(530.0, 0.24, 0.92), (1850.0, 0.26, 0.72), (2750.0, 0.28, 0.28)],
    "mm": [(260.0, 0.26, 0.95), (620.0, 0.32, 0.35), (2100.0, 0.36, 0.08)],
}


def synth_vocal_formant_note(
    midi_start: float,
    dur_s: float,
    *,
    vowel: str = "ah",
    midi_bend_to: Optional[float] = None,
    vel: float = 0.75,
    vibrato_cents: float = 16.0,
    choir_width: float = 0.45,
    breathiness: float = 0.08,
    seed: int = 1,
) -> Tuple[np.ndarray, np.ndarray]:
    """Warm, ethereal stereo vocalise (solo soprano/alto + subtle ensemble halo).
    Honest wordless formant synthesis ('oo / oh / ah / eh / mm'): avoids uncanny robotic
    consonants while providing a genuinely musical human-voice timbre right now!"""
    n = max(int(dur_s * SR), 128)
    t = np.arange(n, dtype=np.float64) / SR
    rng = np.random.default_rng(seed)
    formants = _VOWEL_FORMANTS.get(vowel.lower(), _VOWEL_FORMANTS["ah"])

    # Smooth lyrical vocal pitch curve + natural singing vibrato (~5.2 Hz blooming after 0.22s)
    pitch = np.full(n, float(midi_start), dtype=np.float64)
    if midi_bend_to is not None and abs(midi_bend_to - midi_start) > 1e-4:
        u = np.clip((t - 0.08) / max(min(0.32, 0.45 * dur_s), 0.05), 0.0, 1.0)
        pitch = pitch + (midi_bend_to - midi_start) * (u * u * (3.0 - 2.0 * u))
    if vibrato_cents > 0.5 and dur_s > 0.22:
        ve = np.clip((t - 0.20) / 0.30, 0.0, 1.0) ** 1.6
        vib_semi = (vibrato_cents / 100.0) * ve * np.sin(2.0 * np.pi * (5.25 * t + 0.10 * np.sin(1.4 * t)))
        pitch = pitch + vib_semi

    # Glottal source: 3-voice micro-detuned choir/solo blend (center solo + soft L/R air voices!)
    L = np.zeros(n, dtype=np.float64)
    R = np.zeros(n, dtype=np.float64)
    voices = [
        (0.000, 0.68, 0.0),                        # Center soloist
        (-0.065, 0.30 * choir_width, -0.58),       # Warm left choir halo (-6.5 cents)
        (+0.065, 0.30 * choir_width, +0.58),       # Warm right choir halo (+6.5 cents)
    ]
    for det_semi, amp_v, pan_v in voices:
        if amp_v < 1e-4:
            continue
        freq = 440.0 * (2.0 ** (((pitch + det_semi) - 69.0) / 12.0))
        ph = 2.0 * np.pi * np.cumsum(freq) / SR
        # Rosenberg-like soft glottal harmonic pulse (warm 1/k^1.35 slope — zero harsh buzzy sawtooth!)
        glottal = np.zeros(n, dtype=np.float64)
        max_f = float(np.max(freq))
        for k in range(1, 16):
            if k * max_f > 6200.0:
                break
            glottal += (1.0 / (k ** 1.32)) * np.sin(k * ph + 0.12 * k)
        # Add subtle aspirated breath air around the vocal cords
        air = rng.normal(0.0, 1.0, n) * breathiness
        src = glottal + air
        ang = (pan_v + 1.0) * 0.25 * math.pi
        L += amp_v * src * math.cos(ang)
        R += amp_v * src * math.sin(ang)

    # Apply parallel vocal-tract formant filter bank in FFT domain!
    f = np.fft.rfftfreq(n, 1.0 / SR)
    f_safe = np.maximum(f, 25.0)
    H = np.zeros_like(f)
    for fc, bw, g in formants:
        H += g * np.exp(-0.5 * ((np.log2(f_safe / fc)) / bw) ** 2)
    # Gentle singer's formant presence glow around 2.9 kHz + clean rolloff
    H += 0.14 * np.exp(-0.5 * ((np.log2(f_safe / 2900.0)) / 0.35) ** 2)
    hp = (f ** 2) / (f ** 2 + 120.0 ** 2 + 1e-12)
    lp = 1.0 / (1.0 + (f / 5200.0) ** 4)
    H_tot = H * hp * lp

    L = np.fft.irfft(np.fft.rfft(L) * H_tot, n=n)
    R = np.fft.irfft(np.fft.rfft(R) * H_tot, n=n)

    # Natural vocal breath envelope (soft unhurried onset, expressive mid-note bloom, smooth release)
    atk_s = min(0.16, 0.30 * dur_s)
    rel_s = min(0.24, 0.34 * dur_s)
    env = np.minimum(1.0, t / max(atk_s, 0.03)) * np.minimum(1.0, np.maximum(0.0, (dur_s - t) / max(rel_s, 0.04)))
    bloom = 0.78 + 0.22 * np.sin(np.pi * np.clip(t / max(dur_s, 0.15), 0.0, 1.0))
    scale = 0.44 * vel
    return np.tanh(1.10 * L * env * bloom * scale), np.tanh(1.10 * R * env * bloom * scale)
