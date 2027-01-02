"""
scripts/compose_sana_luminous_pacman_symphony_48s.py
====================================================
Composes SANA's **Luminous Positive-Light 2-Theme 48.000-second Symphony**
(`D Lydian` pure Just Intonation, `D2 = 73.416 Hz`, `100 BPM = 80 beats = 48.000 s`)
with:
  1. **Increased Positive Light Vector:** Bright sunlit D-Lydian harmony (raised 4th
     G# = 45/32, sparkling celesta/harp/flute upper partials, buoyant uplifting energy).
  2. **Two Distinct Stereo Themes for the Two Sides:**
       - Theme L (Left, Discrete Graph Crystal □): Crisp sunlit celesta + marimba
         + plucked harp geometric motif (`pan = -0.58`).
       - Theme R (Right, Continuous Hopf Fibration ○): Soaring golden strings +
         airy silver flute + luminous glass choir cantabile (`pan = +0.58`).
  3. **Exact Wormhole Sphere-Crossing Rhythm + Pac-Man Dot-Chomp Vector:**
       - Synchronized to the exact mathematical crossing times `t_k = k * 0.600 s`
         (`k = 0..79`) when each glowing sphere crosses `x = 0.0` through the
         central golden wormhole ring!
       - Alternating playful upward/downward *waka-pip* harmonic chirp tuned to the
         active D-Lydian harmony + sparkling golden ring-chime, scaled by wormhole
         flow velocity `activity = |sin(2*pi*t/48)|`.
  4. **Circular Wrap-Around Stereo Reverb:** Seamless `48.000 s -> 0.000 s` infinite loop!
"""

from __future__ import annotations

import math
import pathlib
import wave

import numpy as np

SR = 44100
DUR = 48.0
N_SAMP = int(round(SR * DUR))   # 2,116,800 samples exact
BEAT = 0.600                    # 100 BPM -> 80 beats = 48.000 s exact

# Pure Just-Intonation D-LYDIAN (Positive Light Vector: raised #4 = G# = 45/32!)
D2 = 73.416
JI = {
    "D2": D2,        "E2": D2 * 9/8,  "F#2": D2 * 5/4,  "G#2": D2 * 45/32, "A2": D2 * 3/2,  "B2": D2 * 5/3,  "C#3": D2 * 15/8,
    "D3": D2 * 2,    "E3": D2 * 9/4,  "F#3": D2 * 5/2,  "G#3": D2 * 45/16, "A3": D2 * 3,    "B3": D2 * 10/3, "C#4": D2 * 15/4,
    "D4": D2 * 4,    "E4": D2 * 9/2,  "F#4": D2 * 5,    "G#4": D2 * 45/8,  "A4": D2 * 6,    "B4": D2 * 20/3, "C#5": D2 * 15/2,
    "D5": D2 * 8,    "E5": D2 * 9,    "F#5": D2 * 10,   "G#5": D2 * 45/4,  "A5": D2 * 12,   "B5": D2 * 40/3, "C#6": D2 * 15,
    "D6": D2 * 16,
}


def add_circular(buf_l: np.ndarray, buf_r: np.ndarray, t0: float, sig: np.ndarray, pan: float = 0.0, gain: float = 1.0):
    """Add stereo signal into circular 48.000 s buffer (wraps tail cleanly past 48s -> 0s!)."""
    idx0 = int(round(t0 * SR)) % N_SAMP
    n = len(sig)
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


def synth_sunlit_celesta(freq: float, dur: float = 0.95) -> np.ndarray:
    """Theme L (Discrete Graph □): bright, joyful crystalline celesta + marimba pluck."""
    n = int(SR * dur)
    t = np.arange(n) / SR
    env = np.minimum(t / 0.003, 1.0) * np.exp(-t * (3.6 + freq / 600.0))
    sig = (
        0.52 * np.sin(2 * math.pi * freq * t)
        + 0.28 * np.sin(2 * math.pi * 2.0 * freq * t) * np.exp(-t * 4.5)
        + 0.14 * np.sin(2 * math.pi * 3.0 * freq * t) * np.exp(-t * 7.5)
        + 0.08 * np.sin(2 * math.pi * 4.0 * freq * t) * np.exp(-t * 11.0)
        + 0.05 * np.sin(2 * math.pi * 6.0 * freq * t) * np.exp(-t * 16.0)
    )
    return sig * env


def synth_radiant_strings_flute(freq: float, dur: float, attack: float = 0.48, release: float = 0.65) -> np.ndarray:
    """Theme R (Continuous Hopf ○): warm sunlit strings blended with airy golden flute shimmer."""
    n = int(SR * dur)
    t = np.arange(n) / SR
    att = 0.5 - 0.5 * np.cos(math.pi * np.clip(t / max(attack, 0.02), 0.0, 1.0))
    rel = 0.5 - 0.5 * np.cos(math.pi * np.clip((dur - t) / max(release, 0.02), 0.0, 1.0))
    env = att * rel
    vib = 1.0 + 0.0034 * np.sin(2 * math.pi * 5.0 * t) * np.clip(t / 0.55, 0.0, 1.0)
    ph = 2 * math.pi * freq * np.cumsum(vib) / SR
    # Warm strings + airy octave-up flute halo (positive light lift!)
    sig = (
        0.46 * np.sin(ph)
        + 0.26 * np.sin(2 * ph + 0.15)
        + 0.14 * np.sin(3 * ph + 0.4)
        + 0.09 * np.sin(4 * ph)
        + 0.05 * np.sin(5 * ph)
    )
    return sig * env


def synth_luminous_pad(freqs: list[float], dur: float) -> np.ndarray:
    """Shimmering sunlit D-Lydian harmonic halo pad (positive light radiance)."""
    n = int(SR * dur)
    t = np.arange(n) / SR
    att = 0.5 - 0.5 * np.cos(math.pi * np.clip(t / 1.4, 0.0, 1.0))
    rel = 0.5 - 0.5 * np.cos(math.pi * np.clip((dur - t) / 1.6, 0.0, 1.0))
    env = att * rel
    acc = np.zeros(n, dtype=np.float64)
    for idx, f in enumerate(freqs):
        shimmer = 1.0 + 0.0020 * np.sin(2 * math.pi * (0.45 + 0.17 * idx) * t)
        ph = 2 * math.pi * f * np.cumsum(shimmer) / SR
        acc += (0.62 * np.sin(ph) + 0.24 * np.sin(2 * ph) + 0.10 * np.sin(3 * ph)) / len(freqs)
    return acc * env


def synth_pacman_dot_chomp(base_freq: float, step_up: bool = True) -> np.ndarray:
    """
    Playful Pac-Man Vector ('waka-dot-chomp') tuned musically to D-Lydian!
    Alternates upward chirp ('wa-': base -> 1.65*base) and downward chirp ('-ka': 1.65*base -> base)
    over a crisp 92 ms retro-arcade triangle+sine sweep, topped with a sparkling crystal chime
    at the exact millisecond the glowing sphere crosses the golden wormhole ring!
    """
    dur = 0.145
    n = int(SR * dur)
    t = np.arange(n) / SR

    # Core Pac-Man 78 ms pitch-sweep chirp
    t_chirp = 0.078
    u = np.clip(t / t_chirp, 0.0, 1.0)
    if step_up:
        f_inst = base_freq * (0.85 + 0.85 * (u ** 0.85))
    else:
        f_inst = base_freq * (1.70 - 0.85 * (u ** 0.85))
    ph = 2.0 * math.pi * np.cumsum(f_inst) / SR
    # Soft retro triangle wave (fundamental + 1/9 3rd harmonic + subtle 1/25 5th) for unmistakable arcade charm!
    tri = 0.82 * np.sin(ph) - 0.13 * np.sin(3.0 * ph) + 0.05 * np.sin(5.0 * ph)
    env_waka = np.minimum(t / 0.004, 1.0) * np.where(t < t_chirp, 1.0 - 0.35 * u, np.exp(-(t - t_chirp) * 55.0))

    # Sparkling sunlit chime harmonic right on the dot-eat moment (t=0)
    f_chime = base_freq * 2.0
    env_chime = np.minimum(t / 0.002, 1.0) * np.exp(-t * 24.0)
    chime = 0.42 * np.sin(2 * math.pi * f_chime * t) + 0.22 * np.sin(2 * math.pi * 3.0 * base_freq * t)

    return 0.72 * tri * env_waka + 0.35 * chime * env_chime


def circular_reverb(buf_l: np.ndarray, buf_r: np.ndarray, mix: float = 0.24) -> tuple[np.ndarray, np.ndarray]:
    """Circular Schroeder-style multi-tap stereo reverb so t=48.000s wraps cleanly to t=0.000s!"""
    out_l = buf_l.copy()
    out_r = buf_r.copy()
    taps = [
        (int(0.031 * SR), 0.36, 0.22),
        (int(0.059 * SR), 0.22, 0.34),
        (int(0.107 * SR), 0.24, 0.18),
        (int(0.173 * SR), 0.15, 0.20),
        (int(0.251 * SR), 0.12, 0.12),
        (int(0.379 * SR), 0.08, 0.09),
    ]
    wet_l = np.zeros_like(buf_l)
    wet_r = np.zeros_like(buf_r)
    for d, gl, gr in taps:
        wet_l += gl * np.roll(buf_l, d) + (0.35 * gr) * np.roll(buf_r, d)
        wet_r += gr * np.roll(buf_r, d) + (0.35 * gl) * np.roll(buf_l, d)
    return (1.0 - mix) * out_l + mix * wet_l, (1.0 - mix) * out_r + mix * wet_r


def compose_symphony(out_wav: pathlib.Path) -> dict:
    buf_l = np.zeros(N_SAMP, dtype=np.float64)
    buf_r = np.zeros(N_SAMP, dtype=np.float64)

    # 1. Sunlit D-Lydian Radiant Pad Progression (4 x 12.0s movements, major #11 brightness!)
    chords = [
        (0.0,  12.0, ["D3", "A3", "F#4", "C#5", "E5"], 0.17),   # I: Dmaj9 (Dawn Crystal)
        (12.0, 12.0, ["E3", "B3", "G#4", "D5",  "F#5"], 0.21),  # II: E/D Lydian Surge (Radiant Lift!)
        (24.0, 12.0, ["D3", "A3", "G#4", "C#5", "F#5"], 0.23),  # III: Dmaj13#11 (Full Positive Light Counterpoint!)
        (36.0, 12.0, ["A2", "E3", "C#4", "F#4", "A4"],  0.18),  # IV: A6 -> resolves cleanly into Dmaj9 at 0:00!
    ]
    for t0, dur, notes, gain in chords:
        pad = synth_luminous_pad([JI[n] for n in notes], dur + 1.4)
        add_circular(buf_l, buf_r, t0, pad, pan=0.0, gain=gain)

    # 2. THEME L — Left Side (Discrete Graph Crystal □, pan = -0.58)
    #    Playful, bright geometric 8-beat motif repeating & developing across Movements I, III, IV
    motif_L_a = [
        (0.0, "D4"), (0.5, "F#4"), (1.0, "A4"), (1.5, "G#4"),
        (2.0, "A4"), (2.5, "D5"),  (3.0, "B4"), (3.5, "A4"),
        (4.0, "F#4"), (4.5, "A4"), (5.0, "C#5"), (5.5, "B4"),
        (6.0, "A4"), (6.5, "G#4"), (7.0, "F#4"), (7.5, "E4"),
    ]
    motif_L_b = [
        (0.0, "D5"), (0.5, "A4"),  (1.0, "F#5"), (1.5, "E5"),
        (2.0, "D5"), (2.5, "C#5"), (3.0, "B4"),  (3.5, "A4"),
        (4.0, "G#4"), (4.5, "A4"), (5.0, "B4"),  (5.5, "D5"),
        (6.0, "E5"), (6.5, "F#5"), (7.0, "E5"),  (7.5, "C#5"),
    ]
    for bar_start_beat in range(0, 80, 8):
        u_mid = ((bar_start_beat + 4) * BEAT) / DUR
        w1 = 0.50 + 0.33 * math.cos(2.0 * math.pi * u_mid)
        # Keep Theme L sparkling brightly in I, III (counterpoint!), and IV, softer in II
        gain_L = 0.14 + 0.24 * (w1 if not (24.0 <= bar_start_beat * BEAT < 36.0) else 0.78)
        motif = motif_L_a if (bar_start_beat // 8) % 2 == 0 else motif_L_b
        for b_off, note in motif:
            t_note = (bar_start_beat + b_off) * BEAT
            sig = synth_sunlit_celesta(JI[note], dur=0.72)
            # Gentle stereo shimmer on left side
            pan_L = -0.62 + 0.14 * math.sin(b_off)
            add_circular(buf_l, buf_r, t_note, sig, pan=pan_L, gain=gain_L)
            # Sparkle octave-up bell on strong beats in Radiant Counterpoint (Movement III)
            if (24.0 <= t_note < 36.0) and (b_off in (0.0, 2.0, 4.0, 6.0)):
                hi_sig = synth_sunlit_celesta(JI[note] * 2.0, dur=0.55)
                add_circular(buf_l, buf_r, t_note, hi_sig, pan=-0.42, gain=0.11)

    # 3. THEME R — Right Side (Continuous Hopf Fibration ○, pan = +0.58)
    #    Soaring, radiant, sunlit Lydian cantabile melody (peaks in II & III!)
    melody_R = [
        # Subtle warm echo at end of Movement I (0:06 - 0:12)
        (6.0,  3.0, "A4",  0.14), (9.0,  3.0, "F#4", 0.16),
        # Movement II (0:12 - 0:24): Golden Bloom — soaring sunlit ascent!
        (12.0, 2.4, "A4",  0.29), (14.4, 1.8, "B4",  0.30), (16.2, 1.8, "C#5", 0.31),
        (18.0, 2.4, "D5",  0.34), (20.4, 1.8, "E5",  0.35), (22.2, 1.8, "G#5", 0.36),
        # Movement III (0:24 - 0:36): Ecstatic Radiant Counterpoint with Theme L!
        (24.0, 3.0, "A5",  0.35), (27.0, 1.8, "F#5", 0.33), (28.8, 1.2, "E5",  0.31),
        (30.0, 2.4, "D5",  0.33), (32.4, 1.8, "E5",  0.32), (34.2, 1.8, "F#5", 0.31),
        # Movement IV (0:36 - 0:48): Luminous Sunset-into-Dawn Cadence
        (36.0, 3.0, "E5",  0.24), (39.0, 2.4, "C#5", 0.21), (41.4, 2.4, "A4",  0.18),
        (43.8, 4.2, "F#4", 0.15),
    ]
    for t0, dur, note, g_r in melody_R:
        sig_r = synth_radiant_strings_flute(JI[note], dur + 0.45)
        add_circular(buf_l, buf_r, t0, sig_r, pan=+0.58, gain=g_r)
        # Warm fifth-below cello counter-line for lush harmonic warmth
        sig_low = synth_radiant_strings_flute(JI[note] * 0.5, dur + 0.45, attack=0.65, release=0.75)
        add_circular(buf_l, buf_r, t0, sig_low, pan=+0.36, gain=g_r * 0.45)

    # 4. EXACT WORMHOLE SPHERE-CROSSING SYNC + PAC-MAN DOT-CHOMP VECTOR!
    #    Every single beat k = 0..79 (t_k = k * 0.600s), EXACTLY ONE glowing sphere hits
    #    x = 0.000 inside the central golden wormhole ring!
    #    During peak flow (activity > 0.14), we trigger the playful Pac-Man 'waka-pip'
    #    + sparkling golden chime locked to that exact millisecond!
    pacman_scale = ["D4", "E4", "F#4", "G#4", "A4", "B4", "C#5", "D5"]
    n_crossings_triggered = 0
    for beat_k in range(80):
        t_cross = beat_k * BEAT
        u = t_cross / DUR
        flow_vel = math.sin(2.0 * math.pi * u)
        activity = abs(flow_vel)
        if activity < 0.12:
            continue
        # Ascending joyful pitch arc when flowing L -> R, playful descending-then-lifting arc on R -> L
        if flow_vel >= 0:
            note_name = pacman_scale[beat_k % len(pacman_scale)]
        else:
            note_name = pacman_scale[(len(pacman_scale) - 1 - (beat_k % len(pacman_scale)))]
        step_up = (beat_k % 2 == 0)
        chomp = synth_pacman_dot_chomp(JI[note_name], step_up=step_up)
        # Center wormhole stereo image, velocity-scaled so Pac-Man vector surges with sphere stream!
        gain_p = 0.10 + 0.25 * (activity ** 0.85)
        add_circular(buf_l, buf_r, t_cross, chomp, pan=0.0, gain=gain_p)
        n_crossings_triggered += 1

        # Double-time sparkling off-beat mini-dot chomp at peak wormhole surge (activity > 0.72)!
        if activity > 0.72:
            t_half = t_cross + 0.5 * BEAT
            chomp2 = synth_pacman_dot_chomp(JI[note_name] * 1.5, step_up=(not step_up))
            add_circular(buf_l, buf_r, t_half, chomp2, pan=0.0, gain=gain_p * 0.55)

    # 5. Gentle Warm Bass Pulse on D2 / E2 / A2 anchoring the 100 BPM groove
    bass_seq = [
        (0.0, 12.0, "D2"), (12.0, 12.0, "E2"), (24.0, 12.0, "D2"), (36.0, 12.0, "A2")
    ]
    for t_start, seg_dur, bnote in bass_seq:
        for k in range(int(seg_dur / (2 * BEAT))):
            tb = t_start + k * 2.0 * BEAT
            n_b = int(SR * 1.1)
            tt = np.arange(n_b) / SR
            env_b = np.minimum(tt / 0.02, 1.0) * np.exp(-tt * 2.4)
            sig_b = (0.78 * np.sin(2 * math.pi * JI[bnote] * tt) + 0.22 * np.sin(4 * math.pi * JI[bnote] * tt)) * env_b
            add_circular(buf_l, buf_r, tb, sig_b, pan=0.0, gain=0.19)

    # 6. Circular Stereo Reverb + Soft Mastering Limiter
    buf_l, buf_r = circular_reverb(buf_l, buf_r, mix=0.22)
    peak = max(float(np.max(np.abs(buf_l))), float(np.max(np.abs(buf_r))), 1e-9)
    scale = 0.89 / peak
    buf_l = np.tanh(buf_l * scale * 1.12) / math.tanh(1.12) * 0.90
    buf_r = np.tanh(buf_r * scale * 1.12) / math.tanh(1.12) * 0.90

    rms = math.sqrt(0.5 * float(np.mean(buf_l ** 2) + np.mean(buf_r ** 2)))
    rms_dbfs = 20.0 * math.log10(max(rms, 1e-12))
    seam_delta = max(abs(float(buf_l[0] - buf_l[-1])), abs(float(buf_r[0] - buf_r[-1])))
    clipped = int(np.sum((np.abs(buf_l) >= 0.999) | (np.abs(buf_r) >= 0.999)))

    pcm_l = np.clip(np.round(buf_l * 32767.0), -32768, 32767).astype(np.int16)
    pcm_r = np.clip(np.round(buf_r * 32767.0), -32768, 32767).astype(np.int16)
    interleaved = np.empty(2 * N_SAMP, dtype=np.int16)
    interleaved[0::2] = pcm_l
    interleaved[1::2] = pcm_r

    out_wav.parent.mkdir(parents=True, exist_ok=True)
    with wave.open(str(out_wav), "wb") as wf:
        wf.setnchannels(2)
        wf.setsampwidth(2)
        wf.setframerate(SR)
        wf.writeframes(interleaved.tobytes())

    stats = {
        "path": str(out_wav),
        "duration_sec": DUR,
        "bpm": 100.0,
        "mode": "D Lydian (Positive Light Vector)",
        "wormhole_pacman_crossings": n_crossings_triggered,
        "rms_dbfs": round(rms_dbfs, 2),
        "clipped_samples": clipped,
        "loop_seam_delta": round(seam_delta, 5),
    }
    print(f"Composed Luminous 2-Theme Pac-Man Wormhole Symphony -> {out_wav.name} "
          f"(RMS={stats['rms_dbfs']} dBFS, clipped={clipped}, crossings={n_crossings_triggered}, seam={stats['loop_seam_delta']})")
    return stats


if __name__ == "__main__":
    art_dir = pathlib.Path("/home/agy/.gemini/antigravity-cli/brain/5543c501-f96e-40fe-8ebb-74a6169f4217")
    compose_symphony(art_dir / "sana_luminous_pacman_symphony_48s.wav")
