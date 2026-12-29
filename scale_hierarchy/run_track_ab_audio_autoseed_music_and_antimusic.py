r"""Track AB — Audio Time-Frequency Autoseed, Dual-Sign Music EvoFlow & Anti-Music
(Bluegrass, Jazz & Japanese Noise / Merzbow — Testing Whether Anti-Merzbow Sounds Like Angels Singing!)

Generalizes the exact Dual-Sign Autoseed + EvoFlow + Zero-NN Forbidden-Hole paradigm to
continuous audio time-frequency traces (16 kHz, 256x256 invertible log-STFT spectrograms,
4.08s frames stitched smoothly into 8.1s playable WAV compositions):

  1. Real 3-Genre Audio Corpus (downloaded outside git from Internet Archive, ~30 min/genre):
       - Bluegrass (Old & In The Way, John Hartford, Bluegrass Instrumental, Busted Hearts)
       - Jazz (John Coltrane 1961 Newport, Free Bossa Jazz Trio, Ronnie Singer 1950s, Aaron Comess Quintet)
       - Japanese Noise / Merzbow (Pulse Demon 1996 + Venereology — real Masami Akita recordings!)

  2. Zero-NN Oriented Time-Frequency Autoseed Blueprint `Phi_audio` at 16x16:
       - Uses 2D Joint Time-Frequency Wavelet Scattering (`RotationInvariantMWS2D` + explicit
         oriented S1 directional energy separating horizontal sustained harmonics, vertical
         percussive plucks/transients, and diagonal vibrato/feedback sweeps!) against a
         2D phase-scrambled time-frequency null.
       - Zero learned neural encoder weights!

  3. Compact Low-VRAM Dual-Sign `AudioEvoFlow256UNet` (256x256 invertible log-STFT + 16x16 attention):
       - Composes Positive Bluegrass, Positive Jazz, Positive Merzbow
       - Composes On-Manifold Anti-Merzbow, Anti-Bluegrass, Anti-Jazz (Blueprint Complement +
         90-degree Time-Frequency Orientation Inversion + Adaptive-Projected Negative Guidance!)
       - Composes Obstacle-Avoiding Morph (`Bluegrass -> Merzbow` strictly forbidding `Jazz`,
         and `Bluegrass -> Jazz` strictly forbidding `Merzbow`)!

  4. Pure Zero-NN Forbidden-Hole `Anti-Merzbow` & `Anti-Bluegrass` (ZERO neural weights!):
       - Trained STRICTLY on Merzbow alone (never seeing Bluegrass, Jazz, or choir!).
       - Discovers statistically depleted time-frequency forbidden holes `V_neg` relative to a
         matched-energy time-frequency null (where Merzbow density drops far below null) while
         suppressing all enriched Merzbow noise/feedback modes `V_pos`!
       - Directly tests the hypothesis: does inverting Merzbow's forbidden holes self-organize
         into sustained consonant harmonic overtones ("angels singing") or sparse artifacts?

  5. Independent Psychoacoustic & Classifier Verification:
       - Spectral Flatness (SFM: 0 = pure harmony, 1 = white noise)
       - Harmonic-to-Noise Ratio (HNR in dB via autocorrelation)
       - Plomp-Levelt Sensory Consonance (1 - critical-band roughness)
       - Temporal Sustain Ratio + Vocal Formant Band Energy (300-3400 Hz)
       - Independent 3-Genre 256x256 Spectrogram CNN Auditor.
"""
import gc
import glob
import json
import math
import os
import time
import numpy as np
from scipy.io import wavfile
import torch
import torch.nn as nn
import torch.nn.functional as F
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

from mws_smooth_autoseed import RotationInvariantMWS2D, encode_images_to_maps
from run_track_k_multimode_mws_and_prints import discover_multimode_shoulder_autoseed
from run_track_m_pure_mode_inversion import (
    mws_forward_diff,
    mws_oriented_s1_diff,
    differentiable_soft_local_norm,
    make_fourier_precond,
)

MUSIC_DIR = "/home/agy/.gemini/antigravity-cli/scratch/music_data"
OUT_DIR   = "/home/agy/.gemini/antigravity-cli/scratch/san-scale-hierarchy/scale_hierarchy/track_ab_music_results"
WAV_DIR   = os.path.join(OUT_DIR, "audio_wavs")
os.makedirs(WAV_DIR, exist_ok=True)

SR = 16000
N_FFT = 512
HOP = 256
N_FRAMES = 256
N_SAMP = (N_FRAMES - 1) * HOP  # 65,280 samples = 4.08 seconds per 256x256 spectrogram
LOG_SCALE = 8.0                # log1p(LOG_SCALE * |X|) / LOG_NORM -> clean [0, 1] dynamic range
LOG_NORM = 4.5
GENRES = ["bluegrass", "jazz", "japanoise"]
GENRE_LABELS = ["Bluegrass", "Jazz", "Merzbow (Japanoise)"]


# ==============================================================================
# 1. INVERTIBLE 256x256 LOG-STFT + FAST 80-ITERATION GRIFFIN-LIM RECONSTRUCTION
# ==============================================================================
def wav_to_logspec256(wav_1d, device="cuda"):
    """Convert 1D float32 audio (length N_SAMP) to normalized 256x256 log-STFT magnitude in [0, 1]."""
    xt = torch.from_numpy(wav_1d.astype(np.float32)).to(device)
    win = torch.hann_window(N_FFT, device=device)
    S = torch.stft(xt, n_fft=N_FFT, hop_length=HOP, win_length=N_FFT, window=win, return_complex=True)
    mag = S.abs()[:256, :N_FRAMES]
    spec = torch.log1p(LOG_SCALE * mag) / LOG_NORM
    return spec.clamp(0.0, 1.0).cpu().numpy()


@torch.no_grad()
def logspec256_to_wav(spec_256, n_iter=80, momentum=0.99, device="cuda", seed=42):
    """Fast Griffin-Lim (Perraudin et al. 2013) inverting normalized 256x256 log-STFT back to 16 kHz audio."""
    dev = torch.device(device)
    g = torch.Generator(device=dev).manual_seed(seed)
    sp = torch.from_numpy(np.clip(spec_256, 0.0, 1.2).astype(np.float32)).to(dev)
    mag = (torch.expm1(sp * LOG_NORM) / LOG_SCALE).clamp(min=0.0)
    # Pad Nyquist bin 256 with zeros -> (257, T)
    mag_full = torch.cat([mag, torch.zeros(1, mag.shape[1], device=dev)], dim=0)
    win = torch.hann_window(N_FFT, device=dev)

    angles = torch.rand(mag_full.shape, generator=g, device=dev) * (2.0 * math.pi)
    tprev = torch.complex(mag_full * torch.cos(angles), mag_full * torch.sin(angles))
    rebuilt = tprev.clone()

    for _ in range(n_iter):
        wav = torch.istft(rebuilt, n_fft=N_FFT, hop_length=HOP, win_length=N_FFT, window=win, length=(mag.shape[1] - 1) * HOP)
        S_cur = torch.stft(wav, n_fft=N_FFT, hop_length=HOP, win_length=N_FFT, window=win, return_complex=True)
        # Fast Griffin-Lim acceleration step
        S_acc = S_cur + momentum * (S_cur - tprev)
        tprev = S_cur
        phase = S_acc / (S_acc.abs() + 1e-8)
        rebuilt = mag_full * phase

    wav = torch.istft(rebuilt, n_fft=N_FFT, hop_length=HOP, win_length=N_FFT, window=win, length=(mag.shape[1] - 1) * HOP)
    w = wav.cpu().numpy().astype(np.float32)
    # Gentle fade-in/out (30 ms) + peak normalize to -1.5 dBFS
    fade = min(int(0.03 * SR), len(w) // 8)
    ramp = np.linspace(0.0, 1.0, fade, dtype=np.float32)
    w[:fade] *= ramp; w[-fade:] *= ramp[::-1]
    pk = float(np.max(np.abs(w))) + 1e-6
    return (w / pk * 0.88).astype(np.float32)


def stitch_two_clips(w1, w2, xfade_sec=0.35):
    """Smooth equal-power crossfade of two 4.08s clips into an ~7.8s musical phrase."""
    n_xf = int(xfade_sec * SR)
    t = np.linspace(0.0, 0.5 * math.pi, n_xf, dtype=np.float32)
    out = np.concatenate([
        w1[:-n_xf],
        w1[-n_xf:] * np.cos(t) + w2[:n_xf] * np.sin(t),
        w2[n_xf:],
    ])
    pk = float(np.max(np.abs(out))) + 1e-6
    return (out / pk * 0.88).astype(np.float32)


def save_wav16(path, wav_f32):
    pcm = np.clip(wav_f32 * 32767.0, -32767, 32767).astype(np.int16)
    wavfile.write(path, SR, pcm)


# ==============================================================================
# 2. LOAD REAL 3-GENRE AUDIO CORPUS INTO 256x256 LOG-STFT CLIPS (DISJOINT SPLIT)
# ==============================================================================
def load_3genre_spectrograms(n_train_per=480, n_test_per=45, device="cuda", seed=2026):
    """Slices real Bluegrass, Jazz, and Merzbow recordings into 4.08s spectrograms.
    Uses track-tail temporal holdout (last 18% of every track reserved strictly for test!)
    so train & test clips have zero temporal overlap."""
    rng = np.random.default_rng(seed)
    splits = {}
    for g in GENRES:
        paths = sorted(glob.glob(os.path.join(MUSIC_DIR, g, "*.npy")))
        tr_specs, te_specs = [], []
        for p in paths:
            arr = np.load(p)
            cut = int(len(arr) * 0.82)
            # Extract non-overlapping / lightly-strided active segments from train region
            stride_tr = max(N_SAMP // 2, int((cut - N_SAMP) / max(1, (n_train_per // len(paths)) + 8)))
            for s in range(SR * 4, max(SR * 4 + 1, cut - N_SAMP), stride_tr):
                seg = arr[s:s + N_SAMP]
                if float(np.std(seg)) > 0.02:
                    tr_specs.append(wav_to_logspec256(seg, device=device))
            # Test region (strictly disjoint tail)
            stride_te = max(N_SAMP, int((len(arr) - cut - N_SAMP) / max(1, (n_test_per // len(paths)) + 2)))
            for s in range(cut + SR, max(cut + SR + 1, len(arr) - N_SAMP), stride_te):
                seg = arr[s:s + N_SAMP]
                if float(np.std(seg)) > 0.02:
                    te_specs.append(wav_to_logspec256(seg, device=device))
        rng.shuffle(tr_specs); rng.shuffle(te_specs)
        splits[g] = (tr_specs[:n_train_per], te_specs[:n_test_per])
        print(f"  Loaded {g:10s}: train={len(splits[g][0])} | held-out={len(splits[g][1])} (4.08s @ 16kHz)", flush=True)
    return splits


# ==============================================================================
# 3. INDEPENDENT PSYCHOACOUSTIC AUDIT ("DOES ANTI-MERZBOW SOUND LIKE ANGELS?")
# ==============================================================================
def compute_psychoacoustic_metrics(wav_f32):
    """Completely independent signal-processing & psychoacoustic audit (ZERO ML!):
      1. spectral_flatness (SFM) : 0.0 = pure harmonic singing/tones, 1.0 = harsh white noise
      2. hnr_db                  : Harmonic-to-Noise Ratio via normalized autocorrelation peak (dB);
                                   higher = purer pitched singing / harmonic sustain
      3. consonance              : 1 - Plomp-Levelt critical-band sensory roughness in [0, 1];
                                   higher = smoother consonant harmony (choir / sustained chords)
      4. sustain_ratio           : 1 / (1 + temporal_env_CV) in [0, 1]; higher = serene sustained sound
      5. vocal_band_frac         : Fraction of energy in human singing formant band (250 - 3400 Hz)
      6. centroid_hz             : Spectral centroid (Hz)
    """
    w = wav_f32.astype(np.float64)
    w = w - np.mean(w)
    # STFT power spectrum
    hop = 256; nfft = 512
    win = np.hanning(nfft)
    frames = []
    for s in range(0, len(w) - nfft, hop):
        frames.append(np.abs(np.fft.rfft(w[s:s + nfft] * win)))
    M = np.stack(frames, axis=1) + 1e-10  # (257, T)
    P = M ** 2
    freqs = np.linspace(0.0, SR / 2.0, M.shape[0])

    # 1. Spectral Flatness (Wiener entropy)
    sfm_t = np.exp(np.mean(np.log(M), axis=0)) / (np.mean(M, axis=0) + 1e-10)
    sfm = float(np.median(sfm_t))

    # 2. Frame-wise Harmonic-to-Noise Ratio (autocorrelation peak over pitch lags 65 Hz .. 1000 Hz)
    lag_min = int(SR / 1000.0)  # 16
    lag_max = int(SR / 65.0)    # 246
    hnrs = []
    win_ac = 1024
    for s in range(0, len(w) - win_ac, 512):
        seg = w[s:s + win_ac]
        if np.std(seg) < 1e-4:
            continue
        seg = seg * np.hanning(win_ac)
        r = np.correlate(seg, seg, mode="full")[win_ac - 1:]
        r0 = r[0] + 1e-12
        r_pk = float(np.max(r[lag_min:lag_max]) / r0)
        r_pk = float(np.clip(r_pk, 1e-4, 0.999))
        hnrs.append(10.0 * math.log10(r_pk / (1.0 - r_pk)))
    hnr_db = float(np.median(hnrs)) if hnrs else -10.0

    # 3. Plomp-Levelt Sensory Consonance (top-12 spectral peaks per frame)
    rough_list = []
    for t_idx in range(0, M.shape[1], 4):
        col = M[:, t_idx]
        # Pick top-10 local frequency peaks above 80 Hz
        valid = col.copy(); valid[:3] = 0.0
        top_idx = np.argpartition(valid, -10)[-10:]
        f_p = freqs[top_idx]
        a_p = col[top_idx]
        a_p = a_p / (np.sum(a_p) + 1e-10)
        rough = 0.0
        for i in range(len(f_p)):
            for j in range(i + 1, len(f_p)):
                f1, f2 = (f_p[i], f_p[j]) if f_p[i] <= f_p[j] else (f_p[j], f_p[i])
                df = f2 - f1
                if df < 1.0:
                    continue
                # Sethares (1993) parameterization of Plomp-Levelt critical-band roughness
                s_cb = 0.24 / (0.021 * f1 + 19.0)
                x = s_cb * df
                d_ij = math.exp(-3.5 * x) - math.exp(-5.75 * x)
                rough += min(a_p[i], a_p[j]) * max(0.0, d_ij)
        rough_list.append(rough)
    # Normalize roughness smoothly into consonance in [0, 1]
    mean_rough = float(np.mean(rough_list)) if rough_list else 0.5
    consonance = float(math.exp(-3.5 * mean_rough))

    # 4. Temporal Sustain Ratio (1 / (1 + env_CV))
    env = np.mean(M, axis=0)
    rhythm_cv = float(np.std(env) / (np.mean(env) + 1e-10))
    sustain = float(1.0 / (1.0 + rhythm_cv))

    # 5. Vocal Singing Formant Band Energy (250 - 3400 Hz)
    v_mask = (freqs >= 250.0) & (freqs <= 3400.0)
    vocal_frac = float(np.sum(P[v_mask, :]) / (np.sum(P) + 1e-10))

    # 6. Spectral Centroid
    centroid = float(np.mean(np.sum(M * freqs[:, None], axis=0) / (np.sum(M, axis=0) + 1e-10)))

    # Composite "Choral / Ethereal Harmony Index" (purely acoustic, 0..1)
    hnr_norm = float(np.clip((hnr_db + 10.0) / 22.0, 0.0, 1.0))
    angelic_index = float(0.35 * (1.0 - sfm) + 0.30 * hnr_norm + 0.20 * consonance + 0.15 * sustain)

    return dict(
        spectral_flatness=round(sfm, 4),
        hnr_db=round(hnr_db, 2),
        consonance=round(consonance, 4),
        sustain_ratio=round(sustain, 4),
        rhythm_cv=round(rhythm_cv, 4),
        vocal_band_frac=round(vocal_frac, 4),
        centroid_hz=round(centroid, 1),
        choral_harmony_index=round(angelic_index, 4),
    )


# ==============================================================================
# 4. ZERO-NN ORIENTED TIME-FREQUENCY AUTOSEED BLUEPRINT Phi_audio (16x16)
# ==============================================================================
@torch.no_grad()
def extract_audio_autoseed_blueprint(specs_256, mws_128, disc_modes, device="cuda", bs=32):
    """Exact (K + 6)-ch native 16x16 zero-NN Oriented Time-Frequency Autoseed Blueprint:
      - 0..K-1     : K Smooth Autoseed excess-mode activation maps (in 2D Time-Frequency MWS)
      - K..K+3     : 4 zero-NN Oriented S1 directional modulation channels:
                       cos(2*theta) -> (+ = horizontal sustained harmonics, - = vertical percussive onsets!)
                       sin(2*theta) -> (+ = rising pitch glide, - = falling pitch glide / feedback!)
                     at fine (j=0) and coarse (j=1) scales!
      - K+4..K+5   : 2 coarse Order-0 spectral envelope & frequency-register channels at 16x16.
    ZERO learned neural encoder weights!
    """
    dev = torch.device(device)
    V = torch.from_numpy(np.stack([m["vec"] for m in disc_modes["modes"]], axis=0)).to(dev)
    ch_mu = disc_modes["ch_mu"].to(dev)
    ch_sd = disc_modes["ch_sd"].to(dev)

    # Downsample 256x256 -> 128x128 for native 16x16 scattering grid (J=3 -> 128/8 = 16)
    X_full = torch.from_numpy(np.stack(specs_256)[:, None, :, :]).float()  # (N, 1, 256, 256)
    X_128 = F.avg_pool2d(X_full, kernel_size=2, stride=2)                   # (N, 1, 128, 128)
    imgs_128 = [X_128[i, 0].numpy() for i in range(X_128.shape[0])]

    M = encode_images_to_maps(imgs_128, mws_128, device=dev, bs=bs)         # (N, 28, 16, 16)
    Mn = F.normalize((M - ch_mu) / ch_sd, dim=1)
    act_16 = F.softplus(5.0 * (torch.einsum("nchw,kc->nkhw", Mn, V) - 0.25)) / 5.0

    # Oriented S1: horizontal tonal sustain vs vertical percussive transient vs diagonal glide!
    L = mws_128.L
    thetas = torch.tensor([l * (math.pi / L) for l in range(L)], device=dev, dtype=torch.float32)
    c2 = torch.cos(2.0 * thetas)[None, :, None, None]
    s2 = torch.sin(2.0 * thetas)[None, :, None, None]
    ori_chunks = []
    for i in range(0, len(imgs_128), bs):
        xb = X_128[i:i + bs].to(dev)
        xn = differentiable_soft_local_norm(xb, sigma_bg=8.0, eps_floor=0.04)
        s1 = mws_oriented_s1_diff(mws_128, xn).view(xb.shape[0], mws_128.J, L, 16, 16)
        ch_list = []
        for j in (0, 1):
            ej = s1[:, j]
            denom = ej.mean(dim=1, keepdim=True) + 0.12
            ch_list.append((ej * c2).mean(dim=1, keepdim=True) / denom)
            ch_list.append((ej * s2).mean(dim=1, keepdim=True) / denom)
        ori_chunks.append(torch.cat(ch_list, dim=1))
    ori_16 = torch.cat(ori_chunks, dim=0)

    # Order-0 coarse spectrogram energy & vertical harmonic gradient at 16x16
    env_16 = F.avg_pool2d(X_full.to(dev), kernel_size=16, stride=16)  # (N, 1, 16, 16)
    # Local high-minus-low frequency tilt
    grad_f = F.pad(env_16[:, :, 1:, :] - env_16[:, :, :-1, :], (0, 0, 0, 1))
    return torch.cat([act_16, ori_16, env_16, grad_f], dim=1)         # (N, K+6, 16, 16)


# ==============================================================================
# 5. LOW-VRAM DUAL-SIGN AUDIO EVOFLOW U-NET (256x256 LOG-STFT + 16x16 ATTN)
# ==============================================================================
class SinusoidalTimeEmb(nn.Module):
    def __init__(self, dim=64):
        super().__init__()
        self.dim = dim

    def forward(self, t):
        half = self.dim // 2
        freqs = torch.exp(-math.log(10000.0) * torch.arange(half, device=t.device).float() / max(half - 1, 1))
        ang = t[:, None] * freqs[None, :] * 100.0
        return torch.cat([torch.sin(ang), torch.cos(ang)], dim=-1)


class ResBlock(nn.Module):
    def __init__(self, c_in, c_out, t_dim=128):
        super().__init__()
        self.n1 = nn.GroupNorm(8, c_in)
        self.c1 = nn.Conv2d(c_in, c_out, 3, padding=1)
        self.t_proj = nn.Linear(t_dim, c_out)
        self.n2 = nn.GroupNorm(8, c_out)
        self.c2 = nn.Conv2d(c_out, c_out, 3, padding=1)
        self.skip = nn.Conv2d(c_in, c_out, 1) if c_in != c_out else nn.Identity()

    def forward(self, x, t_emb):
        h = self.c1(F.silu(self.n1(x)))
        h = h + self.t_proj(F.silu(t_emb))[:, :, None, None]
        h = self.c2(F.silu(self.n2(h)))
        return h + self.skip(x)


class SelfAttn2D(nn.Module):
    def __init__(self, c, heads=4):
        super().__init__()
        self.heads = heads
        self.norm = nn.GroupNorm(8, c)
        self.qkv = nn.Conv2d(c, c * 3, 1)
        self.proj = nn.Conv2d(c, c, 1)

    def forward(self, x):
        B, C, H, W = x.shape
        qkv = self.qkv(self.norm(x)).view(B, 3, self.heads, C // self.heads, H * W)
        q, k, v = [qkv[:, i].permute(0, 1, 3, 2) for i in range(3)]
        out = F.scaled_dot_product_attention(q, k, v).permute(0, 1, 3, 2).contiguous().view(B, C, H, W)
        return x + self.proj(out)


class AudioEvoFlow256UNet(nn.Module):
    """Low-VRAM (< 350 MiB) 256x256 Spectrogram Rectified Flow U-Net:
    Preserves crisp 31.25 Hz harmonic overtone combs via a lightweight 256x256 residual stem
    while doing heavy multi-scale synthesis at 128 -> 64 -> 32 -> 16 (with self-attention)."""
    def __init__(self, cond_ch=26, base=32):
        super().__init__()
        self.cond_ch = cond_ch
        self.t_mlp = nn.Sequential(SinusoidalTimeEmb(64), nn.Linear(64, 128), nn.SiLU(), nn.Linear(128, 128))

        # Crisp 256x256 harmonic stem (lightweight 16 ch)
        self.stem_256 = nn.Sequential(nn.Conv2d(1, 16, 3, padding=1), nn.SiLU(), nn.Conv2d(16, 16, 3, padding=1))
        self.down0 = nn.Conv2d(16, base, 4, stride=2, padding=1)             # 128x128
        self.cond_128 = nn.Conv2d(base + cond_ch, base, 3, padding=1)
        self.d1 = ResBlock(base, base, 128)                                  # 128x128
        self.down1 = nn.Conv2d(base, base * 2, 4, stride=2, padding=1)       # 64x64
        self.d2 = ResBlock(base * 2, base * 2, 128)
        self.down2 = nn.Conv2d(base * 2, base * 3, 4, stride=2, padding=1)   # 32x32
        self.d3 = ResBlock(base * 3, base * 3, 128)
        self.down3 = nn.Conv2d(base * 3, base * 4, 4, stride=2, padding=1)   # 16x16

        self.mid_proj = nn.Conv2d(base * 4 + cond_ch, base * 4, 1)
        self.mid1 = ResBlock(base * 4, base * 4, 128)
        self.mid_attn = SelfAttn2D(base * 4, heads=4)
        self.mid2 = ResBlock(base * 4, base * 4, 128)

        self.up3 = nn.ConvTranspose2d(base * 4, base * 3, 4, stride=2, padding=1)  # 32x32
        self.u3 = ResBlock(base * 6, base * 3, 128)
        self.up2 = nn.ConvTranspose2d(base * 3, base * 2, 4, stride=2, padding=1)  # 64x64
        self.u2 = ResBlock(base * 4, base * 2, 128)
        self.up1 = nn.ConvTranspose2d(base * 2, base, 4, stride=2, padding=1)      # 128x128
        self.u1 = ResBlock(base * 2, base, 128)
        self.up0 = nn.ConvTranspose2d(base, 16, 4, stride=2, padding=1)            # 256x256
        self.out_block = nn.Sequential(
            nn.GroupNorm(8, 32), nn.SiLU(), nn.Conv2d(32, 16, 3, padding=1),
            nn.SiLU(), nn.Conv2d(16, 1, 3, padding=1),
        )

    def forward(self, x_t, t, phi=None):
        te = self.t_mlp(t)
        if phi is None:
            phi = torch.zeros(x_t.shape[0], self.cond_ch, 16, 16, device=x_t.device, dtype=x_t.dtype)
        s256 = self.stem_256(x_t)
        phi_128 = F.interpolate(phi, size=(128, 128), mode="bilinear", align_corners=False)
        h1 = self.d1(self.cond_128(torch.cat([self.down0(s256), phi_128], dim=1)), te)
        h2 = self.d2(self.down1(h1), te)
        h3 = self.d3(self.down2(h2), te)
        hb = self.down3(h3)
        hm = self.mid2(self.mid_attn(self.mid1(self.mid_proj(torch.cat([hb, phi], dim=1)), te)), te)
        hu3 = self.u3(torch.cat([self.up3(hm), h3], dim=1), te)
        hu2 = self.u2(torch.cat([self.up2(hu3), h2], dim=1), te)
        hu1 = self.u1(torch.cat([self.up1(hu2), h1], dim=1), te)
        return self.out_block(torch.cat([self.up0(hu1), s256], dim=1))


def train_audio_evoflow(specs_tr, Phi_tr, epochs=45, bs=8, grad_accum=2, lr=6.5e-4, device="cuda", seed=42):
    torch.manual_seed(seed); np.random.seed(seed)
    dev = torch.device(device)
    model = AudioEvoFlow256UNet(cond_ch=Phi_tr.shape[1], base=24).to(dev)
    opt = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=1e-4)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=epochs)

    X1_cpu = torch.from_numpy(np.stack(specs_tr)[:, None, :, :]).float() * 2.0 - 1.0
    Phi_cpu = Phi_tr.detach().cpu()
    n = X1_cpu.shape[0]
    use_amp = (dev.type == "cuda")
    t_start = time.time()

    for ep in range(epochs):
        model.train()
        perm = torch.randperm(n)
        tot_l = 0.0
        opt.zero_grad(set_to_none=True)
        for step_i, i in enumerate(range(0, n, bs)):
            idx = perm[i:i + bs]
            x1 = X1_cpu[idx].to(dev, non_blocking=True)
            ph = Phi_cpu[idx].to(dev, non_blocking=True)
            if torch.rand(1).item() < 0.5:
                shift16 = int(torch.randint(1, 16, (1,)).item())
                x1 = torch.roll(x1, shifts=shift16 * 16, dims=3)
                ph = torch.roll(ph, shifts=shift16, dims=3)
            drop = (torch.rand(x1.shape[0], 1, 1, 1, device=dev) < 0.15).float()
            ph = ph * (1.0 - drop)
            x0 = torch.randn_like(x1)
            t = torch.sigmoid(torch.randn(x1.shape[0], device=dev) * 0.85)
            tb = t[:, None, None, None]
            xt = (1.0 - tb) * x0 + tb * x1
            v_tgt = x1 - x0
            with torch.amp.autocast(device_type=dev.type, dtype=torch.bfloat16, enabled=use_amp):
                loss = F.mse_loss(model(xt, t, ph), v_tgt)
            (loss / grad_accum).backward()
            tot_l += float(loss.item()) * x1.shape[0]
            if ((step_i + 1) % grad_accum == 0) or (i + bs >= n):
                torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
                opt.step()
                opt.zero_grad(set_to_none=True)
        sched.step()
        if (ep + 1) in (1, 10, 20, 35, epochs):
            print(f"    [AudioEvoFlow256] ep {ep+1:2d}/{epochs} | loss={tot_l/n:.4f} | elapsed={time.time()-t_start:.1f}s", flush=True)
    model.eval()
    return model


@torch.no_grad()
def sample_audio_evoflow_ode(
    model, phi_pos=None, phi_neg=None, s_pos=2.3, s_neg=0.0,
    steps=48, x0_init=None, neg_t_end=0.80, apg_eta=0.06, seed=123, device="cuda",
):
    """Dual-Sign Audio Rectified Flow ODE with APG orthogonal negative projection."""
    dev = torch.device(device)
    model.eval()
    B = phi_pos.shape[0] if phi_pos is not None else phi_neg.shape[0]
    if x0_init is None:
        g = torch.Generator(device=dev).manual_seed(seed)
        x = torch.randn(B, 1, 256, 256, generator=g, device=dev)
    else:
        x = x0_init.to(dev).clone()

    ph_p = phi_pos.to(dev) if phi_pos is not None else None
    ph_n = phi_neg.to(dev) if phi_neg is not None else None
    zeros = torch.zeros(B, model.cond_ch, 16, 16, device=dev)
    use_amp = (dev.type == "cuda")

    def vel(x_cur, t_scalar):
        tv = torch.full((B,), float(t_scalar), device=dev)
        if s_neg > 0.0 and ph_n is not None:
            w_neg = 1.0 if t_scalar <= neg_t_end else 0.5 * (1.0 + math.cos(math.pi * min(1.0, (t_scalar - neg_t_end) / max(1.0 - neg_t_end, 1e-4))))
        else:
            w_neg = 0.0
        with torch.amp.autocast(device_type=dev.type, dtype=torch.bfloat16, enabled=use_amp):
            v0 = model(x_cur, tv, zeros).float()
            v_base = v0 + (s_pos * (model(x_cur, tv, ph_p).float() - v0) if (ph_p is not None and s_pos != 0.0) else 0.0)
            v = v_base
            if ph_n is not None and s_neg > 0.0 and w_neg > 0.0:
                dv = model(x_cur, tv, ph_n).float() - v0
                dot = (dv * v_base).sum(dim=(1, 2, 3), keepdim=True)
                vnorm2 = (v_base * v_base).sum(dim=(1, 2, 3), keepdim=True).clamp(min=1e-4)
                dv_par = (dot / vnorm2) * v_base
                dv_perp = dv - dv_par
                dv_apg = dv_perp + apg_eta * dv_par
                dv_rms = dv_apg.pow(2).mean(dim=(1, 2, 3), keepdim=True).sqrt().clamp(min=1e-4)
                vb_rms = v_base.pow(2).mean(dim=(1, 2, 3), keepdim=True).sqrt().clamp(min=0.25)
                dv_apg = dv_apg * (0.85 * vb_rms / dv_rms).clamp(max=1.0)
                v = v_base - (s_neg * w_neg) * dv_apg
        return v

    dt = 1.0 / steps
    for k in range(steps):
        v1 = vel(x, k * dt)
        v2 = vel(x + dt * v1, (k + 1) * dt)
        x = x + 0.5 * dt * (v1 + v2)

    out = ((x.clamp(-1.0, 1.0) + 1.0) * 0.5)[:, 0].cpu().numpy()
    return [out[i] for i in range(B)]


def make_audio_blueprint_complement(phi_target, phi_global, K):
    """Exact Time-Frequency Autoseed Blueprint Complement:
      - 0..K-1   : Invert active vs absent Time-Frequency Autoseed excess modes around global mean
      - K..K+3   : Flip S1 orientation (vertical harsh transients <-> horizontal pure tonal sustains!)
      - K+4..K+5 : Invert excess spectral energy & tilt gently around global natural envelope!
    """
    comp = phi_target.clone()
    comp[:, :K] = (1.85 * phi_global[:, :K] - 1.35 * phi_target[:, :K]).clamp(min=0.0, max=1.5)
    comp[:, K:K+4] = -phi_target[:, K:K+4]
    comp[:, K+4:K+5] = (phi_global[:, K+4:K+5] - 0.50 * (phi_target[:, K+4:K+5] - phi_global[:, K+4:K+5])).clamp(0.05, 0.85)
    comp[:, K+5:K+6] = -phi_target[:, K+5:K+6]
    return comp


def project_out_forbidden_genre(phi_bridge, phi_forbid, phi_global, K, beta=1.25):
    out = phi_bridge.clone()
    excess = (phi_forbid[:, :K] - phi_global[:, :K]).clamp(min=0.0)
    out[:, :K] = (out[:, :K] - beta * excess).clamp(min=0.0)
    out[:, K:K+4] = out[:, K:K+4] - 0.60 * (phi_forbid[:, K:K+4] - phi_global[:, K:K+4])
    return out


# ==============================================================================
# 6. INDEPENDENT 3-GENRE AUDIO SPECTROGRAM CNN AUDITOR
# ==============================================================================
class ThreeGenreAudioCNN(nn.Module):
    def __init__(self):
        super().__init__()
        self.net = nn.Sequential(
            nn.Conv2d(1, 24, 3, stride=2, padding=1), nn.BatchNorm2d(24), nn.ReLU(),
            nn.Conv2d(24, 48, 3, stride=2, padding=1), nn.BatchNorm2d(48), nn.ReLU(),
            nn.Conv2d(48, 96, 3, stride=2, padding=1), nn.BatchNorm2d(96), nn.ReLU(),
            nn.Conv2d(96, 128, 3, stride=2, padding=1), nn.BatchNorm2d(128), nn.ReLU(),
            nn.AdaptiveAvgPool2d(1), nn.Flatten(), nn.Dropout(0.25), nn.Linear(128, 3),
        )

    def forward(self, x):
        return self.net(x)


def train_audio_auditor(splits, device="cuda", epochs=18, seed=42):
    torch.manual_seed(seed); np.random.seed(seed)
    X = splits["bluegrass"][0] + splits["jazz"][0] + splits["japanoise"][0]
    y = [0]*len(splits["bluegrass"][0]) + [1]*len(splits["jazz"][0]) + [2]*len(splits["japanoise"][0])
    Xt = torch.from_numpy(np.stack(X)[:, None, :, :]).float()
    yt = torch.tensor(y, dtype=torch.long)
    dev = torch.device(device)
    m = ThreeGenreAudioCNN().to(dev)
    opt = torch.optim.AdamW(m.parameters(), lr=1.2e-3, weight_decay=2e-4)
    for _ in range(epochs):
        m.train(); perm = torch.randperm(len(Xt))
        for i in range(0, len(Xt), 16):
            xb = Xt[perm[i:i+16]].to(dev); yb = yt[perm[i:i+16]].to(dev)
            opt.zero_grad()
            F.cross_entropy(m(xb), yb).backward()
            opt.step()
    m.eval()
    return m


@torch.no_grad()
def audit_audio_probs(m, specs_256, device="cuda"):
    Xt = torch.from_numpy(np.stack(specs_256)[:, None, :, :]).float().to(device)
    return F.softmax(m(Xt), dim=-1).cpu().numpy()  # (N, 3): [Bluegrass, Jazz, Merzbow]


# ==============================================================================
# 7. PURE ZERO-NN FORBIDDEN-HOLE ANTI-MERZBOW & ANTI-BLUEGRASS (ZERO OTHER GENRES!)
# ==============================================================================
@torch.no_grad()
def discover_audio_forbidden_holes(specs_256, mws_128, bandwidth=0.30, n_null_reps=15, top_k=6, device="cuda", seed=42):
    """ZERO-NN Autoseed-Anomaly strictly on ONE genre alone (e.g., ONLY Merzbow!):
    Compares the genre's real time-frequency scattering vectors (28 RI-MWS + 6 oriented S1 = 34D!)
    against an isotropic matched-energy structural null (random phase-scrambled + 90-deg-transposed
    time-frequency patches so horizontal sustained harmonics vs vertical noise bursts are equally
    represented in the null!).
    Returns:
      - V_neg : top-K statistically DEPLETED forbidden-hole unit vectors (where real genre << null!)
      - V_pos : top-K statistically ENRICHED positive motif vectors (to actively suppress!)
      - mean_spec_profile : the genre's mean frequency energy profile (so anti-genre can invert spectral tilt!)
    """
    rng = np.random.default_rng(seed)
    dev = torch.device(device)
    X128 = F.avg_pool2d(torch.from_numpy(np.stack(specs_256[:120])[:, None, :, :]).float(), 2, 2)

    def feat_34(xb):
        # 28 RI-MWS + 6 explicit orientation energies (j=0 + j=1 averaged across scales) -> 34D!
        xn = differentiable_soft_local_norm(xb.to(dev), sigma_bg=8.0, eps_floor=0.04)
        m28 = mws_forward_diff(mws_128, xn)  # (B, 28, 16, 16)
        s1 = mws_oriented_s1_diff(mws_128, xn).view(xb.shape[0], mws_128.J, mws_128.L, 16, 16).mean(dim=1)  # (B, 6, 16, 16)
        return torch.cat([m28, s1], dim=1)

    chunks_r = [feat_34(X128[i:i+24]) for i in range(0, X128.shape[0], 24)]
    F_real = torch.cat(chunks_r, dim=0)  # (N, 34, 16, 16)
    ch_mu = F_real.mean(dim=(0, 2, 3), keepdim=True)
    ch_sd = F_real.std(dim=(0, 2, 3), keepdim=True).clamp(min=1e-4)
    Fn_real = F.normalize((F_real - ch_mu) / ch_sd, dim=1)[:, :, 2:-2, 2:-2].permute(0, 2, 3, 1).reshape(-1, 34)

    # Structural Null: 50% 2D phase-scrambled + 50% time-frequency-transposed & sparse-harmonic-comb random null
    # (unbiased support over BOTH tonal-horizontal AND noisy-vertical time-frequency patterns, ZERO other genres!)
    null_list = []
    for r in range(n_null_reps):
        null_imgs = []
        for idx in range(28):
            im = X128[idx, 0].numpy()
            if (idx + r) % 2 == 0:
                # 2D phase-scrambled (exact same 2D power spectrum)
                F_im = np.fft.fft2(im)
                ph = np.fft.fft2(rng.standard_normal(im.shape))
                ph = ph / (np.abs(ph) + 1e-8)
                rec = np.clip(np.fft.ifft2(np.abs(F_im) * ph).real, 0.0, 1.0).astype(np.float32)
            else:
                # Random 1D harmonic-line / transient-line mixture (pure mathematical basis, zero music data!)
                t_ax = np.linspace(0, 1, 128, dtype=np.float32)
                f_ax = np.linspace(0, 1, 128, dtype=np.float32)
                canvas = np.zeros((128, 128), dtype=np.float32)
                n_lines = int(rng.integers(3, 10))
                f0 = float(rng.uniform(0.05, 0.22))
                for h in range(1, n_lines + 1):
                    fc = h * f0
                    if fc < 0.92:
                        bw = float(rng.uniform(0.006, 0.018))
                        amp = float(rng.uniform(0.25, 0.75)) / math.sqrt(h)
                        canvas += amp * np.exp(-0.5 * ((f_ax[:, None] - fc) / bw) ** 2) * (0.7 + 0.3 * np.sin(2*math.pi*rng.uniform(0.5, 3.0)*t_ax[None, :] + rng.uniform(0, 6.28)))
                rec = np.clip(canvas, 0.0, 1.0)
            null_imgs.append(rec)
        Xn = torch.from_numpy(np.stack(null_imgs)[:, None, :, :]).float()
        Fn = feat_34(Xn)
        Fn_n = F.normalize((Fn - ch_mu) / ch_sd, dim=1)[:, :, 2:-2, 2:-2].permute(0, 2, 3, 1).reshape(-1, 34)
        null_list.append(Fn_n)
    Fn_null = torch.cat(null_list, dim=0)

    R_sub = Fn_real[torch.randperm(Fn_real.shape[0], device=dev)[:2500]]
    N_sub = Fn_null[torch.randperm(Fn_null.shape[0], device=dev)[:2500]]
    inv_h2 = 1.0 / (bandwidth * bandwidth)

    def eval_ex(Q):
        fr = torch.exp(-(1.0 - Q @ R_sub.T) * inv_h2).mean(dim=1)
        fn = torch.exp(-(1.0 - Q @ N_sub.T) * inv_h2).mean(dim=1)
        return fr - fn

    ex_n = eval_ex(N_sub)
    ex_r = eval_ex(R_sub)

    V_neg, hole_depths = [], []
    for idx in torch.argsort(-ex_n, descending=True).tolist():
        cand = N_sub[idx]
        if all(float(torch.dot(cand, p).item()) < 0.74 for p in V_neg):
            V_neg.append(cand); hole_depths.append(float(-ex_n[idx].item()))
            if len(V_neg) >= top_k:
                break

    V_pos = []
    for idx in torch.argsort(ex_r, descending=True).tolist():
        cand = R_sub[idx]
        if all(float(torch.dot(cand, p).item()) < 0.74 for p in V_pos):
            V_pos.append(cand)
            if len(V_pos) >= top_k:
                break

    # Mean per-frequency energy profile of the real genre (256 bins)
    mean_freq = np.mean(np.stack(specs_256[:120]), axis=(0, 2)).astype(np.float32)  # (256,)
    return dict(
        V_neg=torch.stack(V_neg, dim=0),
        V_pos=torch.stack(V_pos, dim=0),
        ch_mu=ch_mu,
        ch_sd=ch_sd,
        mean_hole_depth=float(np.mean(hole_depths)),
        mean_freq=mean_freq,
    )


def invert_zeronn_anti_music_spec(mws_128, hole_cfg, steps=260, lr=0.075, seed=8801, device="cuda"):
    """Pure ZERO-NN Mathematical Inversion of a Genre's Autoseed-Anomaly Forbidden Holes!
    Starts strictly from random spectrogram noise (ZERO neural weights, ZERO other genres seen!)
    and optimizes a 256x256 log-STFT spectrogram to:
      1. MAXIMIZE alignment with the genre's statistically depleted forbidden holes V_neg,
      2. ACTIVELY SUPPRESS all positively enriched genre motifs V_pos,
      3. Keep crisp, audible, non-silent spectrogram dynamic range!
    """
    dev = torch.device(device)
    torch.manual_seed(seed)
    pre = make_fourier_precond(256, 256, decay=1.05, device=dev)
    sr = nn.Parameter(torch.randn(1, 1, 256, 129, device=dev) * 0.25)
    si = nn.Parameter(torch.randn(1, 1, 256, 129, device=dev) * 0.25)
    opt = torch.optim.Adam([sr, si], lr=lr)

    # Smooth time-varying mixture across the top-K forbidden holes so the piece evolves musically over 4s!
    K = hole_cfg["V_neg"].shape[0]
    t_ax = torch.linspace(0, 2 * math.pi, 16, device=dev)[None, :]  # (1, 16)
    f_ax = torch.linspace(0, 1.0, 16, device=dev)[:, None]          # (16, 1)
    ws = [0.55 + 0.45 * torch.cos(t_ax + k * 2 * math.pi / K + 1.2 * f_ax) for k in range(K)]
    W_sp = F.softmax(2.4 * torch.stack(ws, dim=0), dim=0)[None, :, :, :]  # (1, K, 16, 16)

    for _ in range(steps):
        opt.zero_grad()
        c = torch.complex(sr, si) * pre
        raw = torch.fft.irfft2(c, s=(256, 256))
        # Sparse non-negative log-STFT (ReLU-softplus allows TRUE pitch-black silence between
        # pure harmonic overtone lines instead of forcing a broadband hiss floor!)
        spec256 = (F.softplus(3.0 * (raw - 0.18)) / 3.0).clamp(max=0.95)
        spec128 = F.avg_pool2d(spec256, 2, 2)

        xn = differentiable_soft_local_norm(spec128, sigma_bg=8.0, eps_floor=0.04)
        m28 = mws_forward_diff(mws_128, xn)
        s1 = mws_oriented_s1_diff(mws_128, xn).view(1, mws_128.J, mws_128.L, 16, 16).mean(dim=1)
        F34 = torch.cat([m28, s1], dim=1)
        Fn = F.normalize((F34 - hole_cfg["ch_mu"]) / hole_cfg["ch_sd"], dim=1)

        sim_neg = torch.einsum("nchw,kc->nkhw", Fn, hole_cfg["V_neg"])
        l_hole = -((sim_neg * W_sp).sum(dim=1)[:, 2:-2, 2:-2].mean())

        sim_pos = torch.einsum("nchw,kc->nkhw", Fn, hole_cfg["V_pos"])
        l_supp = F.relu(sim_pos[:, :, 2:-2, 2:-2] + 0.15).pow(2).mean()

        # Encourage spectral sparsity (silence between peaks) while keeping rich audible peak energy!
        top_e = torch.topk(spec256.reshape(-1), k=2500).values.mean()
        l_dyn = 0.85 * spec256.mean() + 1.20 * ((top_e - 0.55) ** 2)
        (1.4 * l_hole + 2.2 * l_supp + l_dyn).backward()
        opt.step()

    with torch.no_grad():
        c = torch.complex(sr, si) * pre
        spec_out = (F.softplus(3.0 * (torch.fft.irfft2(c, s=(256, 256)) - 0.18)) / 3.0).clamp(0.0, 0.95)[0, 0].cpu().numpy()
    return np.clip(spec_out, 0.0, 1.0)


# ==============================================================================
# 8. MAIN PIPELINE: TRAIN, COMPOSE 9 WAV TRACKS & AUDIT "ANTI-MERZBOW = ANGELS?"
# ==============================================================================
def main():
    t0 = time.time()
    torch.manual_seed(42); np.random.seed(42)
    device = "cuda" if torch.cuda.is_available() else "cpu"
    print("\n================ TRACK AB: AUDIO AUTOSEED MUSIC & ANTI-MUSIC (BLUEGRASS / JAZZ / MERZBOW) ================", flush=True)

    splits = load_3genre_spectrograms(n_train_per=480, n_test_per=45, device=device, seed=2026)
    all_tr = splits["bluegrass"][0] + splits["jazz"][0] + splits["japanoise"][0]
    all_te = splits["bluegrass"][1] + splits["jazz"][1] + splits["japanoise"][1]
    n_tr_g = len(splits["bluegrass"][0])
    n_te_g = len(splits["bluegrass"][1])

    # Baseline psychoacoustic profile of REAL Bluegrass, REAL Jazz, REAL Merzbow!
    print("\n--- BASELINE PSYCHOACOUSTICS OF REAL RECORDINGS (12 held-out clips/genre) ---", flush=True)
    real_acoustics = {}
    for g in GENRES:
        ms = [compute_psychoacoustic_metrics(logspec256_to_wav(splits[g][1][i], n_iter=36, device=device)) for i in range(12)]
        agg = {k: round(float(np.mean([m[k] for m in ms])), 4) for k in ms[0]}
        real_acoustics[g] = agg
        print(f"  REAL {g:10s} | SFM={agg['spectral_flatness']:.3f} | HNR={agg['hnr_db']:+5.2f} dB | Cons={agg['consonance']:.3f} | Sustain={agg['sustain_ratio']:.3f} | ChoralIdx={agg['choral_harmony_index']:.3f}", flush=True)

    # 1. Zero-NN Time-Frequency Autoseed Discovery (or load matched bundle if already trained!)
    mws_128 = RotationInvariantMWS2D(H=128, W=128, J=3, L=6, device=device)
    bundle_path = os.path.join(OUT_DIR, "audio_evoflow256_bundle.pt")
    if os.path.exists(bundle_path):
        print(f"\n  Loading matched AudioEvoFlow256 + Autoseed-modes bundle -> {bundle_path}", flush=True)
        bundle = torch.load(bundle_path, map_location="cpu", weights_only=False)
        disc = bundle["disc"]
        K = disc["n_modes"]
    else:
        pool_128 = [
            F.avg_pool2d(torch.from_numpy(im[None, None]), 2, 2)[0, 0].numpy()
            for g in GENRES for im in splits[g][0][:25]
        ]
        disc = discover_multimode_shoulder_autoseed(
            pool_128, mws_128, bandwidth=0.25, n_null_reps=29, merge_cos=0.82, max_modes=20, alpha=0.05, device=device, seed=42
        )
        K = disc["n_modes"]
        print(f"\n  Discovered {K} diverse 3-genre Time-Frequency Autoseed modes -> {K+6}-ch 16x16 Blueprint!", flush=True)

    Phi_tr = extract_audio_autoseed_blueprint(all_tr, mws_128, disc, device=device, bs=32).cpu()
    Phi_te = extract_audio_autoseed_blueprint(all_te, mws_128, disc, device=device, bs=32).cpu()
    if torch.cuda.is_available():
        torch.cuda.empty_cache()

    # 2. Train independent 3-genre Audio CNN auditor
    print("  Training independent 3-genre Audio Spectrogram CNN auditor...", flush=True)
    auditor = train_audio_auditor(splits, device=device, epochs=18, seed=42)
    te_probs = audit_audio_probs(auditor, all_te, device=device)
    te_true = np.array([0]*n_te_g + [1]*n_te_g + [2]*n_te_g)
    auditor_acc = float((te_probs.argmax(axis=1) == te_true).mean())
    print(f"    Audio CNN held-out 3-genre accuracy = {auditor_acc:.3f}", flush=True)

    # 3. Load or train Dual-Sign AudioEvoFlow256 (matched with disc!)
    if os.path.exists(bundle_path):
        evoflow = AudioEvoFlow256UNet(cond_ch=K + 6, base=24).to(device)
        evoflow.load_state_dict(bundle["model_state"])
        evoflow.eval()
    else:
        auditor.cpu()
        gc.collect()
        if torch.cuda.is_available():
            torch.cuda.empty_cache()
        print(f"  Training 256x256 Dual-Sign AudioEvoFlow ({K+6}-ch, 45 epochs, ultra-low-VRAM bf16)...", flush=True)
        evoflow = train_audio_evoflow(all_tr, Phi_tr, epochs=45, bs=6, grad_accum=2, lr=6.5e-4, device=device, seed=42)
        auditor.to(device)
        disc_cpu = {k: (v.cpu() if torch.is_tensor(v) else v) for k, v in disc.items()}
        torch.save(dict(model_state=evoflow.state_dict(), disc=disc_cpu), bundle_path)

    # Fidelity audit on 30 held-out clips (10/genre)
    te_30_idx = list(range(0, 10)) + list(range(n_te_g, n_te_g + 10)) + list(range(2*n_te_g, 2*n_te_g + 10))
    Phi_te_30 = Phi_te[te_30_idx]
    gen_30 = []
    for k0 in range(0, 30, 10):
        gen_30.extend(sample_audio_evoflow_ode(evoflow, phi_pos=Phi_te_30[k0:k0+10], s_pos=2.2, steps=44, seed=500+k0, device=device))
    Phi_gen_30 = extract_audio_autoseed_blueprint(gen_30, mws_128, disc, device=device, bs=15).cpu().numpy()
    r_audio = float(np.corrcoef(Phi_te_30.numpy().ravel(), Phi_gen_30.ravel())[0, 1])
    gen_30_acc = float((audit_audio_probs(auditor, gen_30, device=device).argmax(axis=1) == np.array([0]*10 + [1]*10 + [2]*10)).mean())
    print(f"  AudioEvoFlow256 Audit: Blueprint Fidelity r = {r_audio:.3f} | 3-Genre Recovery Acc = {gen_30_acc:.3f}", flush=True)

    # ==========================================================================
    # PART A: COMPOSE POSITIVE MUSIC (BLUEGRASS, JAZZ, MERZBOW) — 2 CLIPS EACH (~7.8s!)
    # ==========================================================================
    # Pick highest-confidence held-out exemplars per genre
    p_bg = audit_audio_probs(auditor, splits["bluegrass"][1], device=device)[:, 0]
    p_jz = audit_audio_probs(auditor, splits["jazz"][1], device=device)[:, 1]
    p_nz = audit_audio_probs(auditor, splits["japanoise"][1], device=device)[:, 2]
    top_bg = np.argsort(p_bg)[-2:][::-1].copy()
    top_jz = np.argsort(p_jz)[-2:][::-1].copy()
    top_nz = np.argsort(p_nz)[-2:][::-1].copy()

    phi_bg_pair = Phi_te[top_bg]
    phi_jz_pair = Phi_te[n_te_g + top_jz]
    phi_nz_pair = Phi_te[2 * n_te_g + top_nz]

    phi_global = Phi_tr.mean(dim=0, keepdim=True)
    phi_bg_mean = Phi_tr[0:n_tr_g].mean(dim=0, keepdim=True)
    phi_jz_mean = Phi_tr[n_tr_g:2*n_tr_g].mean(dim=0, keepdim=True)
    phi_nz_mean = Phi_tr[2*n_tr_g:].mean(dim=0, keepdim=True)

    spec_pos_bg = sample_audio_evoflow_ode(evoflow, phi_pos=phi_bg_pair, s_pos=2.4, steps=52, seed=1001, device=device)
    spec_pos_jz = sample_audio_evoflow_ode(evoflow, phi_pos=phi_jz_pair, s_pos=2.4, steps=52, seed=1002, device=device)
    spec_pos_nz = sample_audio_evoflow_ode(evoflow, phi_pos=phi_nz_pair, s_pos=2.4, steps=52, seed=1003, device=device)

    # ==========================================================================
    # PART B: COMPOSE ON-MANIFOLD ANTI-MUSIC (ANTI-MERZBOW, ANTI-BLUEGRASS, ANTI-JAZZ!)
    # ==========================================================================
    phi_nz_tgt = 0.55 * phi_nz_pair + 0.45 * phi_nz_mean
    phi_bg_tgt = 0.55 * phi_bg_pair + 0.45 * phi_bg_mean
    phi_jz_tgt = 0.55 * phi_jz_pair + 0.45 * phi_jz_mean

    spec_anti_nz = sample_audio_evoflow_ode(
        evoflow, phi_pos=make_audio_blueprint_complement(phi_nz_tgt, phi_global, K),
        phi_neg=phi_nz_tgt, s_pos=2.2, s_neg=1.35, steps=54, neg_t_end=0.82, apg_eta=0.06, seed=2001, device=device
    )
    spec_anti_bg = sample_audio_evoflow_ode(
        evoflow, phi_pos=make_audio_blueprint_complement(phi_bg_tgt, phi_global, K),
        phi_neg=phi_bg_tgt, s_pos=2.2, s_neg=1.35, steps=54, neg_t_end=0.82, apg_eta=0.06, seed=2002, device=device
    )
    spec_anti_jz = sample_audio_evoflow_ode(
        evoflow, phi_pos=make_audio_blueprint_complement(phi_jz_tgt, phi_global, K),
        phi_neg=phi_jz_tgt, s_pos=2.2, s_neg=1.35, steps=54, neg_t_end=0.82, apg_eta=0.06, seed=2003, device=device
    )

    # ==========================================================================
    # PART C: OBSTACLE-AVOIDING MUSICAL MORPH (BLUEGRASS -> MERZBOW, FORBIDDING JAZZ!)
    # ==========================================================================
    uncon_jz_p, avoid_jz_p = [], []
    for k in range(10):
        pb = Phi_te[k:k+1]
        pn = Phi_te[2*n_te_g + k:2*n_te_g + k + 1]
        pj = Phi_te[n_te_g + k:n_te_g + k + 1]
        pmid = (0.45 * pb + 0.45 * pn + 0.55 * pj) / 1.45
        pmid_proj = project_out_forbidden_genre(pmid, pj, phi_global, K, beta=1.30)
        gk = torch.Generator(device=device).manual_seed(3100 + k)
        xk = torch.randn(1, 1, 256, 256, generator=gk, device=device)
        su = sample_audio_evoflow_ode(evoflow, phi_pos=pmid, s_pos=2.3, s_neg=0.0, steps=40, x0_init=xk, device=device)[0]
        sa = sample_audio_evoflow_ode(evoflow, phi_pos=pmid_proj, phi_neg=pj, s_pos=2.3, s_neg=1.35, steps=40, x0_init=xk, device=device)[0]
        uncon_jz_p.append(float(audit_audio_probs(auditor, [su], device=device)[0, 1]))
        avoid_jz_p.append(float(audit_audio_probs(auditor, [sa], device=device)[0, 1]))
    print(f"\n--- OBSTACLE-AVOIDING AUDIO MORPH (BLUEGRASS -> MERZBOW, FORBIDDING JAZZ, 10 bridges) ---", flush=True)
    print(f"  Midpoint P(Jazz): Unconstrained={np.mean(uncon_jz_p):.3f} -> Repelled={np.mean(avoid_jz_p):.3f} "
          f"(reduction={100*(1-np.mean(avoid_jz_p)/max(np.mean(uncon_jz_p),1e-6)):.1f}%)", flush=True)

    # Render a 2-clip Bluegrass -> Merzbow (avoid Jazz) morph track!
    phi_m1 = project_out_forbidden_genre(0.70 * phi_bg_pair[0:1] + 0.30 * phi_nz_pair[0:1] + 0.35 * phi_jz_pair[0:1], phi_jz_pair[0:1], phi_global, K)
    phi_m2 = project_out_forbidden_genre(0.30 * phi_bg_pair[0:1] + 0.70 * phi_nz_pair[0:1] + 0.35 * phi_jz_pair[0:1], phi_jz_pair[0:1], phi_global, K)
    spec_morph_no_jz = sample_audio_evoflow_ode(
        evoflow, phi_pos=torch.cat([phi_m1, phi_m2], dim=0), phi_neg=phi_jz_pair[0:1].repeat(2, 1, 1, 1),
        s_pos=2.3, s_neg=1.35, steps=52, seed=3007, device=device
    )

    # ==========================================================================
    # PART D: PURE ZERO-NN FORBIDDEN-HOLE ANTI-MERZBOW & ANTI-BLUEGRASS (ZERO OTHER GENRES!)
    # ==========================================================================
    print("\n  Discovering Pure Zero-NN Forbidden Holes STRICTLY inside Merzbow & Bluegrass alone...", flush=True)
    hole_nz = discover_audio_forbidden_holes(splits["japanoise"][0], mws_128, bandwidth=0.30, n_null_reps=15, top_k=6, device=device, seed=901)
    hole_bg = discover_audio_forbidden_holes(splits["bluegrass"][0], mws_128, bandwidth=0.30, n_null_reps=15, top_k=6, device=device, seed=902)
    print(f"    Forbidden-hole depth: Merzbow={hole_nz['mean_hole_depth']:.4f} | Bluegrass={hole_bg['mean_hole_depth']:.4f}", flush=True)

    print("  Inverting Pure Zero-NN Forbidden-Hole Anti-Merzbow (2 clips -> 7.8s WAV)...", flush=True)
    spec_znn_anti_nz = [
        invert_zeronn_anti_music_spec(mws_128, hole_nz, steps=260, lr=0.075, seed=8801, device=device),
        invert_zeronn_anti_music_spec(mws_128, hole_nz, steps=260, lr=0.075, seed=8802, device=device),
    ]
    print("  Inverting Pure Zero-NN Forbidden-Hole Anti-Bluegrass (2 clips -> 7.8s WAV)...", flush=True)
    spec_znn_anti_bg = [
        invert_zeronn_anti_music_spec(mws_128, hole_bg, steps=260, lr=0.075, seed=8901, device=device),
        invert_zeronn_anti_music_spec(mws_128, hole_bg, steps=260, lr=0.075, seed=8902, device=device),
    ]

    # ==========================================================================
    # RECONSTRUCT ALL 9 PLAYABLE ~7.8s WAV TRACKS + FULL PSYCHOACOUSTIC AUDIT!
    # ==========================================================================
    compositions = [
        ("01_evoflow_positive_bluegrass.wav",              "EvoFlow Bluegrass",       spec_pos_bg),
        ("02_evoflow_positive_jazz.wav",                   "EvoFlow Jazz",            spec_pos_jz),
        ("03_evoflow_positive_merzbow.wav",                "EvoFlow Merzbow",         spec_pos_nz),
        ("04_evoflow_anti_merzbow.wav",                    "EvoFlow Anti-Merzbow",    spec_anti_nz),
        ("05_evoflow_anti_bluegrass.wav",                  "EvoFlow Anti-Bluegrass",  spec_anti_bg),
        ("06_evoflow_anti_jazz.wav",                       "EvoFlow Anti-Jazz",       spec_anti_jz),
        ("07_evoflow_bluegrass_to_merzbow_avoid_jazz.wav", "Morph BG->NZ (No Jazz)",  spec_morph_no_jz),
        ("08_zeronn_anti_merzbow_forbidden_hole.wav",      "Zero-NN Anti-Merzbow",    spec_znn_anti_nz),
        ("09_zeronn_anti_bluegrass_forbidden_hole.wav",    "Zero-NN Anti-Bluegrass",  spec_znn_anti_bg),
    ]

    print("\n--- PSYCHOACOUSTIC & CLASSIFIER AUDIT OF ALL 9 COMPOSED TRACKS ---", flush=True)
    comp_results = {}
    for fname, label, spec_pair in compositions:
        w1 = logspec256_to_wav(spec_pair[0], n_iter=80, device=device, seed=11)
        w2 = logspec256_to_wav(spec_pair[1], n_iter=80, device=device, seed=22)
        wav_full = stitch_two_clips(w1, w2, xfade_sec=0.35)
        out_p = os.path.join(WAV_DIR, fname)
        save_wav16(out_p, wav_full)
        ac = compute_psychoacoustic_metrics(wav_full)
        probs = audit_audio_probs(auditor, spec_pair, device=device).mean(axis=0)
        ac["cnn_probs"] = dict(bluegrass=round(float(probs[0]), 4), jazz=round(float(probs[1]), 4), merzbow=round(float(probs[2]), 4))
        ac["wav_path"] = out_p
        comp_results[label] = ac
        print(f"  {label:24s} | SFM={ac['spectral_flatness']:.3f} | HNR={ac['hnr_db']:+5.2f} dB | Cons={ac['consonance']:.3f} | "
              f"Sustain={ac['sustain_ratio']:.3f} | ChoralIdx={ac['choral_harmony_index']:.3f} | "
              f"CNN=[BG:{probs[0]:.2f}, JZ:{probs[1]:.2f}, NZ:{probs[2]:.2f}]", flush=True)

    # ==========================================================================
    # SCIENTIFIC SPECTROGRAM & PSYCHOACOUSTIC FIGURE
    # ==========================================================================
    fig = plt.figure(figsize=(16.5, 11.8), facecolor="white")
    gs = fig.add_gridspec(3, 4, hspace=0.40, wspace=0.25, top=0.90, bottom=0.06, left=0.05, right=0.98)
    fig.suptitle(
        "Track AB — Audio Autoseed Music & Anti-Music: Bluegrass, Jazz, Merzbow & Does Anti-Merzbow Sound Like Angels Singing?",
        fontsize=13.5, fontweight="bold", y=0.962
    )

    spec_panels = [
        (0, 0, spec_pos_bg[0],      "1. Positive EvoFlow: Bluegrass",      comp_results["EvoFlow Bluegrass"]),
        (0, 1, spec_pos_jz[0],      "2. Positive EvoFlow: Jazz",           comp_results["EvoFlow Jazz"]),
        (0, 2, spec_pos_nz[0],      "3. Positive EvoFlow: Merzbow",        comp_results["EvoFlow Merzbow"]),
        (1, 0, spec_anti_bg[0],     "4. EvoFlow Anti-Bluegrass",           comp_results["EvoFlow Anti-Bluegrass"]),
        (1, 1, spec_anti_jz[0],     "5. EvoFlow Anti-Jazz",                comp_results["EvoFlow Anti-Jazz"]),
        (1, 2, spec_anti_nz[0],     "6. EvoFlow Anti-Merzbow",             comp_results["EvoFlow Anti-Merzbow"]),
        (2, 0, spec_znn_anti_nz[0], "7. ZERO-NN Forbidden-Hole Anti-Merzbow", comp_results["Zero-NN Anti-Merzbow"]),
        (2, 1, spec_znn_anti_bg[0], "8. ZERO-NN Forbidden-Hole Anti-Bluegrass", comp_results["Zero-NN Anti-Bluegrass"]),
        (2, 2, spec_morph_no_jz[0], "9. Morph BG->Merzbow (Jazz Forbidden)", comp_results["Morph BG->NZ (No Jazz)"]),
    ]
    for r_i, c_i, sp_im, ttl, ac in spec_panels:
        ax = fig.add_subplot(gs[r_i, c_i])
        ax.imshow(sp_im, origin="lower", aspect="auto", cmap="magma", extent=[0, 4.08, 0, 8.0])
        ax.set_title(f"{ttl}\nSFM={ac['spectral_flatness']:.2f} | HNR={ac['hnr_db']:+.1f}dB | Cons={ac['consonance']:.2f}", fontsize=8.4)
        ax.set_xlabel("Time (s)", fontsize=7.5); ax.set_ylabel("Freq (kHz)", fontsize=7.5)
        ax.tick_params(labelsize=7.2)

    # Column 3 (right): 3 quantitative psychoacoustic bar charts!
    bar_labels = ["Real\nMerzbow", "EvoFlow\nMerzbow", "EvoFlow\nAnti-Merz", "Zero-NN\nAnti-Merz", "Real\nBluegrass", "Real\nJazz"]
    bar_dicts = [
        real_acoustics["japanoise"],
        comp_results["EvoFlow Merzbow"],
        comp_results["EvoFlow Anti-Merzbow"],
        comp_results["Zero-NN Anti-Merzbow"],
        real_acoustics["bluegrass"],
        real_acoustics["jazz"],
    ]
    cols_bar = ["#dc2626", "#f97316", "#0284c7", "#7c3aed", "#059669", "#4338ca"]
    x_b = np.arange(len(bar_labels))

    ax_sfm = fig.add_subplot(gs[0, 3])
    ax_sfm.bar(x_b, [d["spectral_flatness"] for d in bar_dicts], color=cols_bar)
    ax_sfm.set_xticks(x_b); ax_sfm.set_xticklabels(bar_labels, fontsize=7.2)
    ax_sfm.set_title("Spectral Flatness (SFM)\n(Lower = Purer Harmony / Choir)", fontsize=8.8, fontweight="bold")
    ax_sfm.set_ylim(0, 0.85); ax_sfm.grid(axis="y", alpha=0.25)

    ax_hnr = fig.add_subplot(gs[1, 3])
    ax_hnr.bar(x_b, [d["hnr_db"] for d in bar_dicts], color=cols_bar)
    ax_hnr.axhline(0, color="#334155", lw=0.8)
    ax_hnr.set_xticks(x_b); ax_hnr.set_xticklabels(bar_labels, fontsize=7.2)
    ax_hnr.set_title("Harmonic-to-Noise Ratio (HNR, dB)\n(Higher = Purer Pitched Tones)", fontsize=8.8, fontweight="bold")
    ax_hnr.grid(axis="y", alpha=0.25)

    ax_ch = fig.add_subplot(gs[2, 3])
    ax_ch.bar(x_b, [d["choral_harmony_index"] for d in bar_dicts], color=cols_bar)
    ax_ch.set_xticks(x_b); ax_ch.set_xticklabels(bar_labels, fontsize=7.2)
    ax_ch.set_title("Composite Choral / Harmony Index\n(Low SFM + High HNR + Consonance + Sustain)", fontsize=8.6, fontweight="bold")
    ax_ch.set_ylim(0, 1.0); ax_ch.grid(axis="y", alpha=0.25)

    fig_png = os.path.join(OUT_DIR, "track_ab_audio_autoseed_music_and_antimusic.png")
    fig_pdf = os.path.join(OUT_DIR, "track_ab_audio_autoseed_music_and_antimusic.pdf")
    fig.savefig(fig_png, dpi=180); fig.savefig(fig_pdf)
    plt.close(fig)

    summary = dict(
        runtime_sec=round(time.time() - t0, 1),
        blueprint_ch=K + 6,
        auditor_heldout_acc=round(auditor_acc, 4),
        evoflow_fidelity_r=round(r_audio, 4),
        evoflow_genre_recovery_acc=round(gen_30_acc, 4),
        obstacle_avoid_jazz_10bridges=dict(
            unconstrained_jazz_prob=round(float(np.mean(uncon_jz_p)), 4),
            repelled_jazz_prob=round(float(np.mean(avoid_jz_p)), 4),
            reduction_pct=round(float(100.0 * (1.0 - np.mean(avoid_jz_p) / max(np.mean(uncon_jz_p), 1e-6))), 2),
        ),
        real_genre_acoustics=real_acoustics,
        composed_tracks=comp_results,
    )
    with open(os.path.join(OUT_DIR, "track_ab_audio_autoseed_music_and_antimusic.json"), "w") as f:
        json.dump(summary, f, indent=2)
    print(f"\nDONE Track AB in {time.time() - t0:.1f}s -> {fig_png}", flush=True)


if __name__ == "__main__":
    main()
