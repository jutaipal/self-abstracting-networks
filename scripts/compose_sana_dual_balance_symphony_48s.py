"""
scripts/compose_sana_dual_balance_symphony_48s.py
=================================================
Composes a seamless 48.000-second infinite-loop Just-Intonation orchestral/chamber
masterpiece in D (`D2 = 73.416 Hz`, 100 BPM = 80 beats = 4 x 12.0 s phases)
PHASE-LOCKED 1-to-1 to SANA's 48.0-second Dual Model Live Balance video:

  - Phase I   (0:00 - 0:12, L1 Discrete Graph Dominance 82% -> 50%):
      *Theme A: The Crystalline Lattice* — crisp plucked crystal harp / marimba
      counterpoint in pure Just Intonation (D, E, F#, A, B) with clockwork precision.
  - Phase II  (0:12 - 0:24, Wormhole Surge -> L2 Continuous Hopf Bloom 50% -> 85%):
      *Theme B: The Golden Wormhole & Villarceau Cantabile* — warm brass/cello
      golden swell bridges into soaring legato bowed strings & iridescent glass choir.
  - Phase III (0:24 - 0:36, Deep Equilibrium — Dual-Giant Counterpoint 85% -> 50%):
      *Theme C: Orthogonal Synthesis* — BOTH discrete crystal rhythm (L1) AND
      continuous Hopf cantabile (L2) interlock in rich two-language counterpoint,
      crowned by shimmering golden harmonic bells on exact 3:2 and 5:4 ratios.
  - Phase IV  (0:36 - 0:48, Inverse Wormhole Return -> Re-Lock 50% -> 82% L1):
      *Theme D: Condensation & Eternal Cadence* — continuous strings resolve gently
      back across the golden throat into the crisp crystal pulse; circular wrap-around
      reverb tail guarantees ZERO click and ZERO discontinuity from 48.000s -> 0.000s!
"""

from __future__ import annotations

import math
import pathlib
import wave

import numpy as np

SR = 44100
DUR = 48.0
N_SAMP = int(round(SR * DUR))  # 2,116,800 samples exact!
BEAT = 0.600                   # 100 BPM -> 80 beats = 48.000 s exact!

# Pure Just Intonation scale rooted on D2 = 73.416 Hz
D2 = 73.416
JI = {
    "D2": D2, "E2": D2 * 9/8, "F#2": D2 * 5/4, "G2": D2 * 4/3, "A2": D2 * 3/2, "B2": D2 * 5/3, "C#3": D2 * 15/8,
    "D3": D2 * 2, "E3": D2 * 9/4, "F#3": D2 * 5/2, "G3": D2 * 8/3, "A3": D2 * 3, "B3": D2 * 10/3, "C#4": D2 * 15/4,
    "D4": D2 * 4, "E4": D2 * 9/2, "F#4": D2 * 5, "G4": D2 * 16/3, "A4": D2 * 6, "B4": D2 * 20/3, "C#5": D2 * 15/2,
    "D5": D2 * 8, "E5": D2 * 9, "F#5": D2 * 10, "A5": D2 * 12,
}


def add_circular(buf_l: np.ndarray, buf_r: np.ndarray, t0: float, sig: np.ndarray, pan: float = 0.0, gain: float = 1.0):
    """Add stereo signal into circular 48.000s buffer (wraps tail cleanly past 48s -> 0s!)."""
    idx0 = int(round(t0 * SR)) % N_SAMP
    n = len(sig)
    # Equal-power pan (-1 left .. +1 right)
    ang = (pan + 1.0) * math.pi / 4.0
    gl = gain * math.cos(ang)
    gr = gain * math.sin(ang)
    end = idx0 + n
    if end <= N_SAMP:
        buf_l[idx0:end] += gl * sig
        buf_r[idx0:end] += gr * sig
    else:
        k = N_SAMP - idx0
        buf_l[idx0:] += gl * sig[:k]
        buf_r[idx0:] += gr * sig[:k]
        rem = n - k
        buf_l[:rem] += gl * sig[k:]
        buf_r[:rem] += gr * sig[k:]


def synth_crystal_pluck(freq: float, dur: float = 1.15) -> np.ndarray:
    """Crisp discrete acoustic crystal/harp-marimba tone (Language 1 □)."""
    n = int(SR * dur)
    t = np.arange(n) / SR
    env = np.minimum(t / 0.004, 1.0) * np.exp(-t * (3.2 + freq / 450.0))
    sig = (
        0.58 * np.sin(2 * math.pi * freq * t)
        + 0.24 * np.sin(2 * math.pi * 2.0 * freq * t) * np.exp(-t * 5.0)
        + 0.11 * np.sin(2 * math.pi * 3.0 * freq * t) * np.exp(-t * 8.5)
        + 0.07 * np.sin(2 * math.pi * 4.0 * freq * t) * np.exp(-t * 14.0)
    )
    return sig * env


def synth_bowed_hopf(freq: float, dur: float, attack: float = 0.65, release: float = 0.85, vib_rate: float = 4.6) -> np.ndarray:
    """Warm, continuous legato string / Villarceau glass cantabile (Language 2 ○)."""
    n = int(SR * dur)
    t = np.arange(n) / SR
    att = np.clip(t / max(attack, 0.02), 0.0, 1.0)
    att = 0.5 - 0.5 * np.cos(math.pi * att)
    rel = np.clip((dur - t) / max(release, 0.02), 0.0, 1.0)
    rel = 0.5 - 0.5 * np.cos(math.pi * rel)
    env = att * rel
    vib = 1.0 + 0.0032 * np.sin(2 * math.pi * vib_rate * t) * np.clip(t / 0.8, 0.0, 1.0)
    ph = 2 * math.pi * freq * np.cumsum(vib) / SR
    sig = (
        0.52 * np.sin(ph)
        + 0.25 * np.sin(2 * ph + 0.2)
        + 0.13 * np.sin(3 * ph + 0.5)
        + 0.06 * np.sin(4 * ph)
        + 0.04 * np.sin(5 * ph)
    )
    return sig * env


def synth_golden_horn_bell(freq: float, dur: float = 3.2) -> np.ndarray:
    """Warm golden Kintsugi wormhole brass/bell resonance (the Chart-Transfer Seam □ ⋈ ○)."""
    n = int(SR * dur)
    t = np.arange(n) / SR
    env = (0.5 - 0.5 * np.cos(math.pi * np.clip(t / 0.18, 0.0, 1.0))) * np.exp(-t * 1.15)
    sig = (
        0.50 * np.sin(2 * math.pi * freq * t)
        + 0.26 * np.sin(2 * math.pi * 1.5 * freq * t) * np.exp(-t * 1.5)
        + 0.16 * np.sin(2 * math.pi * 2.0 * freq * t) * np.exp(-t * 2.1)
        + 0.08 * np.sin(2 * math.pi * 2.5 * freq * t) * np.exp(-t * 3.0)
    )
    return sig * env


def circular_reverb(buf_l: np.ndarray, buf_r: np.ndarray, mix: float = 0.26) -> tuple[np.ndarray, np.ndarray]:
    """Circular Schroeder-style multi-tap stereo reverb so t=48s wraps seamlessly into t=0s!"""
    out_l = buf_l.copy()
    out_r = buf_r.copy()
    taps_l = [(0.047, 0.34), (0.089, 0.26), (0.149, 0.19), (0.233, 0.13), (0.371, 0.09)]
    taps_r = [(0.053, 0.34), (0.097, 0.26), (0.163, 0.19), (0.257, 0.13), (0.389, 0.09)]
    wet_l = np.zeros_like(buf_l)
    wet_r = np.zeros_like(buf_r)
    for d_s, g in taps_l:
        k = int(round(d_s * SR))
        wet_l += g * np.roll(buf_l, k) + 0.35 * g * np.roll(buf_r, k + 31)
    for d_s, g in taps_r:
        k = int(round(d_s * SR))
        wet_r += g * np.roll(buf_r, k) + 0.35 * g * np.roll(buf_l, k + 47)
    return (1.0 - mix) * out_l + mix * wet_l, (1.0 - mix) * out_r + mix * wet_r


def compose_48s(out_wav: pathlib.Path) -> None:
    buf_l = np.zeros(N_SAMP, dtype=np.float64)
    buf_r = np.zeros(N_SAMP, dtype=np.float64)

    # Exact balance profile matching the 48.0-second video:
    #   w1(t) = 0.50 + 0.33 * cos(2*pi*t/48)  (L1 peak at t=0s & 48s; L2 peak at t=24s!)
    #   activity(t) = |sin(2*pi*t/48)|        (Wormhole peaks at t=12s & t=36s!)
    def w1_at(t: float) -> float:
        return 0.50 + 0.33 * math.cos(2.0 * math.pi * t / DUR)

    def act_at(t: float) -> float:
        return abs(math.sin(2.0 * math.pi * t / DUR))

    # 1. CONTINUOUS SUB-BASS PEDAL & HARMONIC BED (4 x 12s harmonic progression: D -> A -> Bm7 -> G -> D)
    chords = [
        (0.0,  12.0, ["D2", "A2", "D3", "F#3"]),  # Phase I:  D major (Crystal tonic)
        (12.0, 12.0, ["A2", "E3", "A3", "C#4"]),  # Phase II: A major (Wormhole lift -> Hopf bloom)
        (24.0, 12.0, ["B2", "F#3", "B3", "D4"]),  # Phase III: B minor / D6 (Two Giants peak counterpoint)
        (36.0, 12.0, ["G2", "D3", "A3", "E4"]),   # Phase IV: Gsus2/9 -> seamless circular return to D2!
    ]
    for t0, cdur, notes in chords:
        # Modulate string fullness by continuous weight w2 = 1 - w1!
        w2_mid = 1.0 - w1_at(t0 + 0.5 * cdur)
        pad_gain = 0.14 + 0.24 * w2_mid
        for idx, n in enumerate(notes):
            pan = -0.35 + 0.70 * (idx / max(len(notes) - 1, 1))
            # Right-biased panning as L2 Continuous Math grows!
            pan = 0.5 * pan + 0.28 * w2_mid
            add_circular(buf_l, buf_r, t0, synth_bowed_hopf(JI[n], cdur + 1.4, attack=1.6, release=1.8), pan=pan, gain=pad_gain * (0.85 if idx == 0 else 0.52))

    # 2. LANGUAGE 1 (LEFT ENGINE): DISCRETE CRYSTALLINE ARPEGGIO & POLYRHYTHM (80 beats = 48.0s)
    # Prominent in Phase I (0-12s), recedes into whisper in Phase II (16-24s), returns in Phase III/IV!
    pattern_l1 = [
        "D4", "A4", "F#4", "E4", "D4", "A4", "B4", "F#4",
        "A3", "E4", "A4", "F#4", "E4", "D4", "A4", "E4",
        "B3", "F#4", "D5", "A4", "F#4", "B4", "D5", "E5",
        "G3", "D4", "A4", "F#4", "E4", "D4", "A4", "F#4",
    ]
    for step in range(160):  # eighth notes (0.300 s each -> 160 * 0.300 = 48.000 s exact!)
        t = step * (BEAT / 2.0)
        w1 = w1_at(t)
        # Keep crystal pulse crisp during L1 & Equilibrium; drop gently at L2 peak (t ~ 22-26s)
        if w1 < 0.23 and (step % 2 == 1):
            continue
        note = pattern_l1[(step // 1) % len(pattern_l1)]
        accent = 1.18 if (step % 4 == 0) else (0.92 if step % 2 == 0 else 0.68)
        gain = (0.04 + 0.24 * (w1 ** 1.25)) * accent
        # Left-channel spatialization matching the LEFT Discrete Crystal!
        pan = -0.58 + 0.22 * math.sin(step * 0.7)
        add_circular(buf_l, buf_r, t, synth_crystal_pluck(JI[note], dur=0.95), pan=pan, gain=gain)

    # 3. LANGUAGE 2 (RIGHT ENGINE): SOARING HOPF VILLARCEAU CANTABILE MELODY (Phase II & III!)
    # Expressive long-breathed melodic arc across t = 10.8s .. 40.8s (spatialized RIGHT!)
    hopf_melody = [
        (10.8, 3.0, "A4", 0.75),
        (13.8, 2.4, "B4", 0.85),
        (16.2, 3.6, "D5", 1.00),
        (19.8, 2.4, "C#5", 0.92),
        (22.2, 3.6, "A4", 1.00),
        (25.8, 2.4, "F#5", 1.05),
        (28.2, 3.0, "E5", 1.00),
        (31.2, 3.0, "D5", 0.95),
        (34.2, 2.4, "B4", 0.85),
        (36.6, 3.6, "A4", 0.72),
        (40.2, 3.0, "F#4", 0.50),
    ]
    for t0, mdur, note, vel in hopf_melody:
        w2 = 1.0 - w1_at(t0 + 0.5 * mdur)
        g = vel * (0.10 + 0.22 * w2)
        add_circular(buf_l, buf_r, t0, synth_bowed_hopf(JI[note], mdur + 0.9, attack=0.45, release=0.85, vib_rate=5.1), pan=0.46, gain=g)
        # Warm lower-sixth / fifth cello counter-voice inside the Hopf core
        add_circular(buf_l, buf_r, t0 + 0.3, synth_bowed_hopf(JI[note] * 0.5, mdur + 0.9, attack=0.55, release=0.95, vib_rate=4.3), pan=0.22, gain=g * 0.55)

    # 4. CENTER WORMHOLE: GOLDEN KINTSUGI TRANSFER CHIMES (centered pan=0.0, peaking at t=12s & t=36s!)
    wormhole_cues = [
        (9.6,  "A3", 0.55), (12.0, "E4", 0.95), (14.4, "A4", 0.75),  # Forward crossing L1 -> L2
        (24.0, "D4", 0.70),                                          # Hopf apogee shimmer
        (33.6, "A4", 0.65), (36.0, "E4", 0.95), (38.4, "D4", 0.75),  # Return crossing L2 -> L1
        (0.0,  "D3", 0.65),                                          # Eternal cycle downbeat
    ]
    for t0, note, vel in wormhole_cues:
        add_circular(buf_l, buf_r, t0, synth_golden_horn_bell(JI[note], dur=3.8), pan=0.0, gain=0.22 * vel)

    # Apply circular stereo reverb so t=48.000s wraps seamlessly into t=0.000s!
    mix_l, mix_r = circular_reverb(buf_l, buf_r, mix=0.26)
    # Soft peak-safe mastering to -1.5 dBFS (zero clipping!)
    peak = max(float(np.max(np.abs(mix_l))), float(np.max(np.abs(mix_r))), 1e-9)
    target = 10.0 ** (-1.5 / 20.0)
    mix_l = np.tanh(mix_l / peak * 1.15) * (target / math.tanh(1.15))
    mix_r = np.tanh(mix_r / peak * 1.15) * (target / math.tanh(1.15))

    rms_db = 20.0 * math.log10(math.sqrt(0.5 * float(np.mean(mix_l**2 + mix_r**2))) + 1e-12)
    clipped = int(np.sum((np.abs(mix_l) >= 0.999) | (np.abs(mix_r) >= 0.999)))
    # Check circular seam jump between sample -1 and sample 0!
    seam_jump = max(abs(float(mix_l[-1] - mix_l[0])), abs(float(mix_r[-1] - mix_r[0])))

    stereo = np.empty((N_SAMP, 2), dtype=np.int16)
    stereo[:, 0] = np.clip(np.round(mix_l * 32767.0), -32768, 32767).astype(np.int16)
    stereo[:, 1] = np.clip(np.round(mix_r * 32767.0), -32768, 32767).astype(np.int16)

    with wave.open(str(out_wav), "wb") as wf:
        wf.setnchannels(2)
        wf.setsampwidth(2)
        wf.setframerate(SR)
        wf.writeframes(stereo.tobytes())

    print(
        f"Composed 48.000s Just-Intonation Dual-Balance Symphony -> {out_wav.name} "
        f"(RMS={rms_db:.1f} dBFS, clipped={clipped}, loop_seam_delta={seam_jump:.5f})"
    )


if __name__ == "__main__":
    art = pathlib.Path("/home/agy/.gemini/antigravity-cli/brain/5543c501-f96e-40fe-8ebb-74a6169f4217")
    compose_48s(art / "sana_dual_balance_symphony_48s.wav")
