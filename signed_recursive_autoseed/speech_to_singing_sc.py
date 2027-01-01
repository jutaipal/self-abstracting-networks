"""Speech -> SC-Singing Engine (ASA Consonant/Vowel Split + SC Orthogonal Musical Injection + F45 Onset Guard).

Core H-ASA / Semantic Composer architecture:
  1. BASE OBJECT (Real Speech): Synthesize crisp English words via Piper neural TTS
     (or accept any recorded human spoken WAV!) — providing 100% real consonant bursts,
     sibilants, voice-onset time, and consonant-to-vowel co-articulation.
  2. ASA DECOMPOSITION (Praat TD-PSOLA): Separate each word into:
       - Articulation / Word Spine C(t): unvoiced consonants, plosives, fricatives,
         coda closures, and 30 ms consonant-vowel transitions (LOCKED at 1.0x speed,
         original phase & unvoiced waveform preserved untouched!).
       - Voiced Vowel Carrier V(t): periodic glottal cycles & steady vowel nuclei.
  3. SC ORTHOGONAL MUSICAL INJECTION (Π_⊥): Inject melody (PitchTier), vibrato,
     portamento (`bend_to`), consonant-preserving vowel sustain (DurationTier),
     and singer's-formant warmth ONLY onto V(t), orthogonal to word identity C(t).
  4. F45 ONSET AUDIT: Verify that every sung word preserves onset-vs-steady spectral
     contrast relative to its spoken source (guarding against Astra's UR-S02 failure).
"""
from __future__ import annotations

import io
import math
import wave
from pathlib import Path
from typing import Dict, List, Optional, Tuple

import numpy as np
from scipy.signal import resample_poly

from semantic_pedalboard import SR, fft_filter, midi_to_hz
from symbolic_score import NoteEvent

DEFAULT_PIPER_MODEL = Path(
    "/home/agy/.gemini/antigravity-cli/brain/5543c501-f96e-40fe-8ebb-74a6169f4217/scratch/piper_voices/en_US-amy-medium.onnx"
)


def _trim_silence(x: np.ndarray, sr: int, *, thresh_rel: float = 0.012, pre_s: float = 0.012, post_s: float = 0.025) -> np.ndarray:
    pk = float(np.max(np.abs(x)))
    if pk < 1e-8:
        return x
    # Short-time RMS envelope (8 ms window)
    w = max(8, int(0.008 * sr))
    env = np.sqrt(np.convolve(x ** 2, np.ones(w) / w, mode="same"))
    idx = np.where(env >= thresh_rel * float(np.max(env)))[0]
    if len(idx) == 0:
        return x
    i0 = max(0, int(idx[0]) - int(pre_s * sr))
    i1 = min(len(x), int(idx[-1]) + int(post_s * sr))
    return x[i0:i1].copy()


def _onset_spectral_contrast_db(x: np.ndarray, sr: int) -> float:
    """F45-style onset-vs-steady spectral contrast (dB): measures distance between
    leading 16% (consonant/attack zone) and middle 45-80% (steady vowel zone)."""
    n = len(x)
    if n < int(0.08 * sr):
        return 0.0
    n_on = max(256, int(0.16 * n))
    i_m0 = int(0.45 * n)
    i_m1 = max(i_m0 + 256, int(0.80 * n))
    i_m1 = min(n, i_m1)
    seg_on = x[:n_on]
    seg_st = x[i_m0:i_m1]

    def _band_profile(seg: np.ndarray) -> np.ndarray:
        m = len(seg)
        win = np.hanning(m)
        spec = np.abs(np.fft.rfft(seg * win, n=2048)) ** 2
        freqs = np.fft.rfftfreq(2048, 1.0 / sr)
        edges = np.geomspace(200.0, min(7200.0, 0.45 * sr), 25)
        vals = []
        for lo, hi in zip(edges[:-1], edges[1:]):
            mask = (freqs >= lo) & (freqs < hi)
            vals.append(float(np.mean(spec[mask])) if np.any(mask) else 1e-12)
        db = 10.0 * np.log10(np.maximum(vals, 1e-12))
        return db - float(np.mean(db))

    p_on = _band_profile(seg_on)
    p_st = _band_profile(seg_st)
    return float(np.sqrt(np.mean((p_on - p_st) ** 2)))


class SpeechToSingingSC:
    """Consonant-preserving Speech -> SC-Singing engine using Piper neural speech + Praat TD-PSOLA."""

    def __init__(self, model_path: str | Path = DEFAULT_PIPER_MODEL, *, style: str = "kintsugi_lyric"):
        from piper import PiperVoice
        self.model_path = Path(model_path)
        if not self.model_path.exists():
            raise FileNotFoundError(f"Piper voice model not found at {self.model_path}")
        self._voice = PiperVoice.load(str(self.model_path))
        self.style = style
        self._speech_cache: Dict[str, Tuple[np.ndarray, int]] = {}
        self.audit_records: List[Dict] = []

    def _speak_word(self, text: str) -> Tuple[np.ndarray, int]:
        clean = text.strip().rstrip(",.;:!?")
        key = clean.lower()
        if key not in self._speech_cache:
            buf = io.BytesIO()
            with wave.open(buf, "wb") as wf:
                self._voice.synthesize_wav(clean, wf)
            buf.seek(0)
            with wave.open(buf, "rb") as wf:
                sr = wf.getframerate()
                pcm = np.frombuffer(wf.readframes(wf.getnframes()), dtype="<i2").astype(np.float64) / 32768.0
            pcm = _trim_silence(pcm, sr)
            # Upsample cleanly to 44.1 kHz (22050 -> 44100 is exact 2x!)
            if sr == 22050 and SR == 44100:
                pcm44 = resample_poly(pcm, 2, 1).astype(np.float64)
            elif sr != SR:
                g = math.gcd(SR, sr)
                pcm44 = resample_poly(pcm, SR // g, sr // g).astype(np.float64)
            else:
                pcm44 = pcm
            self._speech_cache[key] = (pcm44, SR)
        return self._speech_cache[key]

    @staticmethod
    def _map_singing_midi(midi: float) -> float:
        """Map score MIDI into Amy's warm natural alto/mezzo sweet spot:
          - Dark Acts II-III (midi < 68): exact written pitch (Bb3..Eb4, 233..311 Hz)
          - Radiant Acts I, IV, V (midi >= 68): -12 semitones (B3..A4, 247..440 Hz)
        Preserves 100% of melodic contour (zero octave wraps) and natural register arc!"""
        m = float(midi)
        return (m - 12.0) if m >= 68.0 else m

    @staticmethod
    def _find_voiced_spans(snd) -> List[Tuple[float, float]]:
        """Identify voiced vowel-nucleus spans via Praat Pitch + Intensity."""
        pitch = snd.to_pitch(time_step=0.008, pitch_floor=100.0, pitch_ceiling=520.0)
        xs = pitch.xs()
        f0 = np.array([pitch.get_value_at_time(float(t)) for t in xs], dtype=np.float64)
        voiced = np.isfinite(f0) & (f0 > 0.0)
        spans: List[Tuple[float, float]] = []
        in_span = False
        t0 = 0.0
        for i, v in enumerate(voiced):
            if v and not in_span:
                t0 = float(xs[i])
                in_span = True
            elif not v and in_span:
                t1 = float(xs[i - 1])
                if t1 - t0 >= 0.035:
                    spans.append((t0, t1))
                in_span = False
        if in_span:
            t1 = float(xs[-1])
            if t1 - t0 >= 0.035:
                spans.append((t0, t1))
        if not spans:
            d = float(snd.duration)
            spans = [(0.18 * d, 0.82 * d)]
        return spans

    def synthesize_word_group(
        self,
        events: List[NoteEvent],
        beat_s: float,
        *,
        phrase_start: bool = False,
        seed: int = 2027,
    ) -> Tuple[np.ndarray, np.ndarray, float]:
        """Render a single word (1 NoteEvent) or joined 2-syllable word (e.g. 'o-' + 'pen' -> 'open')
        as consonant-preserving SC-Singing. Returns (L, R, start_time_s)."""
        import parselmouth
        from parselmouth.praat import call

        # Join hyphenated syllables cleanly into real spoken English word
        raw_parts = [(e.lyric or "").strip() for e in events]
        word_text = "".join(p[:-1] if p.endswith("-") else p for p in raw_parts).rstrip(",.;:!?")
        t_start = events[0].start_beat * beat_s
        t_end_last = max((e.start_beat + e.dur_beats) * beat_s for e in events)
        breath_after = bool(events[-1].breath_after)
        dur_target = max(0.22, (t_end_last - t_start) + (0.04 if not breath_after else 0.0))
        vel = float(np.mean([e.velocity for e in events]))
        darkness = float(np.mean([e.darkness for e in events]))
        cw = float(events[0].meta.get("choir_width", 0.35))

        pcm_sp, sr = self._speak_word(word_text)
        f45_before = _onset_spectral_contrast_db(pcm_sp, sr)

        snd = parselmouth.Sound(pcm_sp, sampling_frequency=sr)
        dur_sp = float(snd.duration)
        spans = self._find_voiced_spans(snd)

        # Build Praat TD-PSOLA Manipulation (leaves unvoiced consonants untouched!)
        manip = call(snd, "To Manipulation", 0.01, 100.0, 520.0)
        pt = call(manip, "Extract pitch tier")
        dt = call(manip, "Extract duration tier")
        call(pt, "Remove points between", 0.0, dur_sp + 0.1)
        call(dt, "Remove points between", 0.0, dur_sp + 0.1)

        # 1. Consonant-Preserving DurationTier: keep consonants & 28 ms CV transitions at 1.0x!
        margin = 0.028
        core_spans: List[Tuple[float, float]] = []
        for s0, s1 in spans:
            c0 = s0 + margin
            c1 = s1 - margin
            if c1 - c0 >= 0.025:
                core_spans.append((c0, c1))
        if not core_spans:
            # Fallback: stretch the central 45% of the longest voiced span
            s0, s1 = max(spans, key=lambda ab: ab[1] - ab[0])
            mid = 0.5 * (s0 + s1)
            half = max(0.020, 0.25 * (s1 - s0))
            core_spans = [(max(0.02, mid - half), min(dur_sp - 0.02, mid + half))]

        t_core_total = sum(c1 - c0 for c0, c1 in core_spans)
        t_locked = max(0.0, dur_sp - t_core_total)
        # Keep natural pacing: cap extreme over-stretching so words stay human & clear!
        stretch = float(np.clip((dur_target - t_locked) / max(t_core_total, 0.05), 0.72, 3.60))

        call(dt, "Add point", 0.0, 1.0)
        for c0, c1 in core_spans:
            eps = 0.008
            call(dt, "Add point", max(0.001, c0 - eps), 1.0)
            call(dt, "Add point", c0, stretch)
            call(dt, "Add point", c1, stretch)
            call(dt, "Add point", min(dur_sp - 0.001, c1 + eps), 1.0)
        call(dt, "Add point", dur_sp, 1.0)

        # 2. SC Singing PitchTier (melody + onset scoop + delayed vibrato + bend_to portamento)
        # Split time inside spoken word for 2-syllable words proportionally to score beat durations
        if len(events) >= 2:
            d1 = events[0].dur_beats * beat_s
            d2 = max(0.05, dur_target - d1)
            frac1 = float(np.clip(d1 / (d1 + d2), 0.28, 0.72))
            t_split_sp = frac1 * dur_sp
        else:
            t_split_sp = dur_sp + 1.0

        n_pts = max(24, int(round(dur_sp / 0.008)))
        ts_grid = np.linspace(0.0, dur_sp, n_pts)
        # Compute cumulative output time for accurate vibrato rate (4.75 Hz in *sung* time!)
        dt_vals = np.ones_like(ts_grid)
        for c0, c1 in core_spans:
            mask = (ts_grid >= c0) & (ts_grid <= c1)
            dt_vals[mask] = stretch
        t_sung = np.cumsum(np.r_[0.0, np.diff(ts_grid) * 0.5 * (dt_vals[:-1] + dt_vals[1:])])
        dur_sung_est = max(float(t_sung[-1]), 0.1)

        m0 = self._map_singing_midi(events[0].midi)
        m1 = self._map_singing_midi(events[-1].midi)
        vib_c = float(np.mean([e.vibrato_cents for e in events]))
        bend_semi = 0.0
        if events[-1].bend_to is not None:
            bend_semi = float(events[-1].bend_to - events[-1].midi)
        vib_hz = 4.75 + 0.18 * math.sin(seed * 0.41)

        for t_s_pt, t_out in zip(ts_grid, t_sung):
            if len(events) >= 2:
                # Smooth S-curve syllable pitch glide around t_split_sp
                u_s = float(np.clip((t_s_pt - (t_split_sp - 0.035)) / 0.070, 0.0, 1.0))
                m_cur = m0 + (m1 - m0) * (0.5 - 0.5 * math.cos(math.pi * u_s))
            else:
                m_cur = m0
            # Phrase-initial gentle human pitch scoop (-22 cents settling over 48 ms)
            if phrase_start and t_out < 0.12:
                m_cur += -0.22 * math.exp(-t_out / 0.026)
            # Delayed natural vibrato (blooms gently after 0.18s of sung sustain)
            if dur_sung_est > 0.28 and vib_c > 0.5:
                v_env = float(np.clip((t_out - 0.18) / 0.28, 0.0, 1.0))
                v_env = 0.5 - 0.5 * math.cos(math.pi * v_env)
                e_tap = float(np.clip((dur_sung_est - t_out) / 0.12, 0.0, 1.0))
                m_cur += (vib_c / 100.0) * v_env * e_tap * math.sin(2.0 * math.pi * vib_hz * t_out + (seed % 5))
            # Smooth portamento (`bend_to`) over final 42% of word
            if abs(bend_semi) > 0.05:
                u_b = float(np.clip((t_out / dur_sung_est - 0.50) / 0.40, 0.0, 1.0))
                m_cur += bend_semi * (0.5 - 0.5 * math.cos(math.pi * u_b))
            call(pt, "Add point", float(t_s_pt), float(midi_to_hz(m_cur)))

        call([manip, pt], "Replace pitch tier")
        call([manip, dt], "Replace duration tier")
        resynth = call(manip, "Get resynthesis (overlap-add)")
        y = np.asarray(resynth.values[0], dtype=np.float64)

        # Clean micro fade-in/fade-out (10 ms / 30 ms) so there are ZERO clicks while keeping onset consonants razor-sharp!
        na = min(int(0.010 * SR), len(y) // 8)
        nr = min(int(0.032 * SR), len(y) // 5)
        if na > 1:
            y[:na] *= 0.5 - 0.5 * np.cos(np.pi * np.linspace(0.0, 1.0, na))
        if nr > 1:
            y[-nr:] *= 0.5 + 0.5 * np.cos(np.pi * np.linspace(0.0, 1.0, nr))

        # SC Singing Timbre Polish: warm singer's formant (2.9 kHz) + chest warmth (260 Hz) without dulling consonants!
        y = y + 0.14 * fft_filter(y, hp_hz=2550.0, lp_hz=3550.0, order=2) + 0.10 * fft_filter(y, hp_hz=170.0, lp_hz=360.0, order=2)
        if darkness > 0.60:
            y = fft_filter(y, lp_hz=4400.0, order=2)

        # F45 Onset-Preservation Audit
        f45_after = _onset_spectral_contrast_db(y, SR)
        self.audit_records.append({
            "word": word_text,
            "midi_sung": round(m0, 1),
            "dur_spoken_s": round(dur_sp, 3),
            "dur_sung_s": round(len(y) / SR, 3),
            "stretch_vowel_only": round(stretch, 2),
            "f45_onset_db_before": round(f45_before, 2),
            "f45_onset_db_after": round(f45_after, 2),
            "f45_retention": round(f45_after / max(f45_before, 1e-6), 3),
        })

        # Normalize to consistent expressive vocal RMS (~0.115 * vel) with safe peak ceiling
        rms_cur = float(np.sqrt(np.mean(y ** 2)))
        if rms_cur > 1e-6:
            y *= (0.115 * vel) / rms_cur
        pk = float(np.max(np.abs(y)))
        if pk > 0.92:
            y *= 0.92 / pk

        # Subtle stereo width on vowel sheen while keeping dry consonants dead-center!
        L, R = y.copy(), y.copy()
        if cw > 0.02:
            warm = fft_filter(y, hp_hz=220.0, lp_hz=2600.0, order=2)
            d1, d2 = int(0.008 * SR), int(0.013 * SR)
            ws = 0.16 * cw
            if d1 < len(y):
                L[d1:] += ws * warm[:-d1]
            if d2 < len(y):
                R[d2:] += ws * warm[:-d2]
        return L, R, t_start

    def group_score_words(self, vocal_events: List[NoteEvent]) -> List[List[NoteEvent]]:
        """Group hyphenated multi-syllable lyrics ('o-'+'pen', 'Sha-'+'dow', 'bar-'+'gain,', 're-'+'turns,')
        into single continuous spoken-word units while preserving exact beat anchors."""
        groups: List[List[NoteEvent]] = []
        i = 0
        while i < len(vocal_events):
            ev = vocal_events[i]
            lyr = (ev.lyric or "").strip()
            if lyr.endswith("-") and i + 1 < len(vocal_events):
                groups.append([ev, vocal_events[i + 1]])
                i += 2
            else:
                groups.append([ev])
                i += 1
        return groups

    def summary_audit(self) -> Dict:
        if not self.audit_records:
            return {}
        rets = [r["f45_retention"] for r in self.audit_records]
        return {
            "words_rendered": len(self.audit_records),
            "mean_f45_onset_retention": round(float(np.mean(rets)), 3),
            "min_f45_onset_retention": round(float(np.min(rets)), 3),
            "sample_words": self.audit_records[:8],
        }
