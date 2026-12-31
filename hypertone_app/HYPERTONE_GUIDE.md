# HYPERTONE STUDIO & DESKTOP — 1-Page Owner's Manual

> **What is HYPERTONE?** A self-abstracting synthesizer and live musical partner built on reversible hierarchical MDL coding, Kantorovich–Novozhilov shadow-price nesting (`A ⊃ B`), and $\Sigma^{-1}$-orthogonalized manifold steering. Plug in **any MIDI instrument** (keyboard, MIDI guitar, breath controller, drum pads, DAW) or play on QWERTY (`A–K` / `W–P`).

---

## 1. Quick Launch (OS-Specific `.venv` Setup)
**macOS (`zsh`) & Ubuntu / Linux:**
```bash
git clone -b signed-recursive-autoseed https://github.com/jutaipal/self-abstracting-networks.git
cd self-abstracting-networks
python3 -m venv .venv && source .venv/bin/activate
python3 -m pip install --upgrade pip
python3 -m pip install numpy scipy soundfile mido sounddevice
# Launch Desktop App (or add --browser if pywebview is not installed):
python3 hypertone_app/desktop/hypertone_desktop.py
```
**Windows (PowerShell):**
```powershell
git clone -b signed-recursive-autoseed https://github.com/jutaipal/self-abstracting-networks.git
cd self-abstracting-networks
py -m venv .venv; .\.venv\Scripts\Activate.ps1
py -m pip install numpy scipy soundfile mido sounddevice
py hypertone_app/desktop/hypertone_desktop.py
```
**Remote Linux over SSH (Full Mac GUI + Mac Ruark/Headphone Audio + Mac Web MIDI — no `ssh -X`!):**
```bash
ssh -L 8768:127.0.0.1:8768 user@your-linux-host
# Inside SSH:
source .venv/bin/activate && python3 signed_recursive_autoseed/hypertone_studio_server.py --host 127.0.0.1 --port 8768
# Then open http://127.0.0.1:8768 in Chrome/Edge on your Mac!
```

| Platform | Command / File | Notes |
|---|---|---|
| **Desktop App (Mac / Win / Linux)** | `python3 hypertone_app/desktop/hypertone_desktop.py` (or double-click `Launch_HYPERTONE_Mac.command` / `Launch_HYPERTONE_Windows.bat`) | Native CoreAudio/WASAPI DAC selector, CoreMIDI/WinMM hardware MIDI bridge, OSC UDP `:9000`, per-session token guard |
| **Browser Studio Server** | `python3 signed_recursive_autoseed/hypertone_studio_server.py --port 8768` | Open `http://127.0.0.1:8768` in Chrome/Edge for instant Web MIDI |
| **Tutorial Website (Zero Install)** | `open hypertone_app/tutorial_site/index.html` | Standalone interactive guide + 7 real rendered MP3 audio demos |
| **Offline Mobile PWA** | `hypertone_app/www/index.html` | 4-tab phone-first touch synth (works offline) |
| **VST3 / AU DAW Plugin** | `cmake -B build_vst -S hypertone_app/vst_plugin` (or GitHub Actions `HYPERTONE-VST3-AU-*`) | macOS AU (`.component`) + VST3, Windows VST3, Linux VST3 — drop on any guitar/MIDI/turntable track! |
| **Embedded C++17 Stompbox** | `g++ -O3 -std=c++17 hypertone_app/cpp_core/hypertone_stompbox.cpp -o hypertone_stompbox` | Zero-dependency real-time 128-sample hardware pedal DSP + MC Red Plenty turntable engine |

---

## 2. Signal Architecture
```
[Any MIDI Instrument / QWERTY / On-Screen Keys]
        │  Notes + Velocity + CC1/CC2/CC11/CC64/CC74 + Pitch Bend
        ▼
  ┌─────────────────────────────────────────────────────────────────────┐
  │ 4-LEVEL ABSTRACTION SWITCH:  L0 NOTES · L1 MOTIF · L2 GRAMMAR · L3  │
  └──────────────────────────┬──────────────────────────────────────────┘
                             │
        ┌────────────────────┼────────────────────┐
        ▼                    ▼                    ▼
  INJECT: MAIN          ⊃ NEST (B)          ▲ MACRO (A)
  Steers lead &        Leaves Host A       Steers ALL bars'
  opening 2 bars       chords intact;      chords, arc (Build/
  of harmony           fills open rests    Breathe) & Host style
        │                    │                    │
        └────────────────────┴────────────────────┘
                             ▼
   [Auto Band (Host A)]  +  [Split or Linked Keys Layer (Vision/Hit)]
                             │
         ┌───────────────────┴───────────────────┐
         ▼                                       ▼
   ▶ STUDIO STREAM                     🏓 WALL PING-PONG RESPONDER
   Gapless 1B/2B/4B loop               Silent until you play & pause;
   with live steering                  fires back a musical answer!
```

---

## 3. The Four Keyboard Abstraction Levels (`L0–L3`)
- **`L0 · NOTES`:** Zero-latency playable solo synth (never overrides the Band's sequence).
- **`L1 · MOTIF` (Default):** Play any riff, melody, or chord fragment. HYPERTONE runs **inverse 3-mer MDL** on your intervals and timing (`dt_ms`, velocity) to infer chord quality, rhythmic intensity, and closest style community (`G1–G6` / `U1..Un`), steering the Band within `1B` / `2B` / `4B`!
- **`L2 · GRAMMAR`:** Your keys become a live composition console — white keys fire cadences & counterpoint (`ii-V-I`, `Tritone`, `Decept`, `Borrow`, `Pedal`, `Q↔A`, `★Theme`, `↗Build`, `↘Breath`, `⟳Mod+2`, `↕Invert`, `⇄Retro`, `½Aug`, `2×Dim`, `⛓Seq`); purple black keys fire **`VISION` (`V1–V3`) & `⚡ WARP 11`**.
- **`L3 · MANIFOLD`:** Play **styles as chords** — left-hand white keys (`A·G1..G6`) blend Host `A` communities via $\Sigma^{-1}$; right-hand white keys (`B·G1..G6`) blend Nested `B` communities; black keys switch nesting (`Flat / Pocket / Full`) and Vision (`V1–V3 / WARP 11`). Notes from any 88-key piano or 24-fret MIDI guitar automatically fold into the operator range!

---

## 4. Independent Band vs. Keys (`LINKED` vs. `SPLIT`)
- **`LINKED`:** Band and Keys share one `VISION` / `HIT` / `EDGY` setting.
- **`SPLIT`:** Unlock cross-layer contrast:
  - **`BAND=HIT · KEYS=VIS`:** Tight, catchy Auto Band groove + Visionary/microtonal Keys.
  - **`BAND=VIS · KEYS=HIT`:** Alien Visionary Band soundscape + singable Hit Hook Keys.

---

## 5. Universal MIDI Instrument & "Abstraction Pedalboard" Mapping
Click **`🔌 CONNECT MIDI`** (Chrome/Edge Web MIDI) or pick your device in **`HYPERTONE DESKTOP` → Hardware MIDI** (macOS CoreMIDI / Windows WinMM / Linux ALSA). Set **`CH: ALL`** for MPE or 6-channel hex MIDI guitars; **`CH 10`** maps drum-pad velocity onto `LIVE!` dynamics.

| MIDI Message | Abstraction Parameter | Musical Effect |
|---|---|---|
| **Note On + Velocity** | `L0–L3` + `userEvents` | Solo / Motif MDL steering / Grammar / Manifold + Ping-Pong trigger |
| **CC 1 (Mod Wheel)** | `Edgy` (or `KEY VIS` in `SPLIT`) | Sweeps from grounded hook toward visionary tension |
| **CC 2 / CC 11 (Breath / Expr Pedal)** | `A ⊃ B` Nesting Depth | Blow harder (EWI) or press pedal (guitar) to deepen nested counterpoint |
| **CC 74 (Slide / Brightness)** | `Hit` (or `KEY HIT` in `SPLIT`) | Pulls toward radio-hook clarity |
| **CC 64 (Sustain Pedal)** | `★ Theme Lock` | Holds down the current motif while you improvise around it |
| **Pitch Bend** | Live Bend + `Σ⁻¹ RELAX` | Bends live pitch; extreme bends (`>72%`) relax manifold constraints ("abstraction distortion") |
| **CC 16 (DJ Jog Wheel)** | MC Red Plenty Scratch | Baby-scratch, chirp, or scrub L1 motif / L3 manifold directly from a DJ controller |
| **CC 8 / CC 9 (Crossfader)** | Battle Crossfader (`A ⇄ B`) | Blends Host Deck `A` against Nested/Scratch Deck `B` |
| **CC 17 (Cut Switch)** | `✂ TRANSFORM CUT` | Razor-sharp hip-hop transformer audio chop while scratching |

---

## 6. 🏓 Wall Ping-Pong Responder Mode (Zero-Loop Call & Response)
1. Click **`🏓 RESPONDER: OFF`** → turns **`ON`** (stops any continuous loop).
2. Pick your pause gap (**`450ms Fast`** / **`650ms Wall`** / **`1000ms Chill`**).
3. Play a 2–8 note phrase on any MIDI instrument or QWERTY (`A–K`), then **pause**.
4. HYPERTONE bounces a harmonized 1–2 bar answer right back (honoring `MAIN` / `⊃ NEST (B)` / `▲ MACRO (A)` and `SPLIT`), then goes quiet and listens for your next shot!

---

## 7. Six 30-Second Starter Recipes (Also Built Into `📖 ? TUTORIAL`)
1. **Radio Band + Visionary Keys:** `SPLIT` → `BAND=HIT · KEYS=VIS` → `L1 · MOTIF` → `MAIN`.
2. **Pocket-Nested Shredder:** `Host=Jazz`, `Nest=Metal`, `Pocket A⊃B`, `INJECT=⊃ NEST (B)` → play fast licks into the band's rests.
3. **Conduct the Whole Band:** `INJECT=▲ MACRO (A)`, `2B` → play slow notes to make all bars *Breathe*, fast notes to *Build*.
4. **Live Counterpoint Console:** Switch to `L2 · GRAMMAR` → hit `Tritone`, `Invert`, `Q↔A`, and `⚡ WARP 11` live.
5. **Play the Style Manifold:** Switch to `L3 · MANIFOLD` → press 2–3 left-hand keys together to morph Host styles smoothly.
6. **Wall Ping-Pong Duel:** Click **`🏓 RESPONDER`** → play a short riff on guitar/keys, pause `0.65s`, trade phrases with the wall!
7. **🎛️ MC Red Plenty Turntable & Battle Mixer:** Click **`🎛️ MC RED PLENTY`** (or Recipe #7) → drag the 45 RPM vinyl platter (or keys `[` / `]` / MIDI `CC 16`) across **`VINYL PCM`** (real forward/reverse scratch), **`MOTIF SCRUB (L1)`** (palindrome/double-time flicks), or **`MANIFOLD SCRATCH (L3)`** (whip the Kantorovich–Novozhilov shadow-price needle!), with **`✂ TRANSFORM CUT`**, **`⏪ BACKSPIN`**, **`🔁 BEAT JUGGLE (1/8 · 1/4)`**, and **`📻 VINYL CRACKLE`**!

*(Tip: Click **`📂 + LOAD FEATURE`** to drop any `.mid`, `.wav`, or `.mp3` — HYPERTONE self-abstracts it into a live paired `A/B` slider `U1..Un` and reports its exact MDL novelty gain in bits/note!)*
