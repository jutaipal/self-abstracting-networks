#!/usr/bin/env python3
"""
HYPERTONE DESKTOP — Native macOS / Windows / Linux Studio Application Launcher
===============================================================================
Unifies our local Python Studio DSP engine (`hypertone_studio_server.py`) with:
  1. Native Desktop Window (`pywebview` on macOS WKWebView / Windows WebView2, with
     automatic default-browser fallback when headless or `pywebview` is absent).
  2. Native Low-Latency Audio Output Device Selection (`sounddevice` -> CoreAudio on
     macOS, WASAPI on Windows, ALSA/PipeWire on Linux — pick Ruark DAC, planar magnetics,
     or Mac headphone output right inside the app!).
  3. Native Hardware MIDI Keyboard Input (`mido` + `python-rtmidi` -> CoreMIDI on macOS,
     WinMM on Windows) forwarding live notes straight into HYPERTONE's sequence steering!
  4. Optional Studio `.sf2` SoundFont Support (`pyfluidsynth` when installed).
  5. Live `/api/state` endpoint for 1-click Audio-Visual Sync with `METAPAINTER STUDIO MK.IV`!

Usage:
    python3 hypertone_app/desktop/hypertone_desktop.py
    python3 hypertone_app/desktop/hypertone_desktop.py --headless --port 8768
"""
from __future__ import annotations

import argparse
import base64
import importlib.util
import io
import json
import os
import secrets
import socket
import struct
import sys
import threading
import time
import webbrowser
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from typing import Any, Dict, List, Optional

import numpy as np
import soundfile as sf

# Resolve bundle path whether running from source OR frozen inside a PyInstaller macOS .app / Windows .exe!
if getattr(sys, "frozen", False) and hasattr(sys, "_MEIPASS"):
    BUNDLE_ROOT = sys._MEIPASS  # type: ignore[attr-defined]
    STUDIO_SERVER_PATH = os.path.join(BUNDLE_ROOT, "signed_recursive_autoseed", "hypertone_studio_server.py")
else:
    DESKTOP_DIR = os.path.dirname(os.path.abspath(__file__))
    APP_ROOT = os.path.dirname(DESKTOP_DIR)
    BUNDLE_ROOT = os.path.dirname(APP_ROOT)
    STUDIO_SERVER_PATH = os.path.join(BUNDLE_ROOT, "signed_recursive_autoseed", "hypertone_studio_server.py")

_spec = importlib.util.spec_from_file_location("hypertone_studio_server", STUDIO_SERVER_PATH)
assert _spec is not None and _spec.loader is not None
HSS = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(HSS)

# Optional native desktop hardware backends (graceful fallback if running headless/minimal)
try:
    import sounddevice as sd  # type: ignore
except Exception:
    sd = None

try:
    import mido  # type: ignore
except Exception:
    mido = None

try:
    import webview  # type: ignore
except Exception:
    webview = None


class DesktopHardwareBridge:
    """Manages native CoreAudio/WASAPI output devices, CoreMIDI/WinMM keyboard input, and state sync."""

    def __init__(self, engine: Any):
        self.engine = engine
        self.selected_audio_device: Optional[int] = None
        self.selected_midi_port: Optional[str] = None
        self.loaded_sf2_path: Optional[str] = None
        self.native_audio_enabled: bool = False
        self.live_midi_notes: List[int] = []
        self.live_midi_events: List[Dict[str, Any]] = []
        self._midi_queue: List[Dict[str, Any]] = []
        self._midi_seq: int = 0
        self._last_midi_ts: float = 0.0
        self._osc_queue: List[Dict[str, Any]] = []
        self._osc_seq: int = 0
        self.osc_port: int = 0
        self._osc_sock: Optional[socket.socket] = None
        self.last_state: Dict[str, Any] = {
            "hostW": [0.25, 0.15, 0.85, 0.20, 0.10, 0.55],
            "nestW": [0.15, 0.65, 0.20, 0.45, 0.15, 0.70],
            "nestAmt": 0.58,
            "hit": 0.35,
            "edgy": 0.68,
            "live": 0.62,
            "relax": 0.20,
            "bpm": 112.0,
            "qaMode": False,
        }
        self._lock = threading.Lock()
        self._midi_in = None

    def list_audio_devices(self) -> List[Dict[str, Any]]:
        if sd is None:
            return []
        out = []
        try:
            default_out = sd.default.device[1] if isinstance(sd.default.device, (list, tuple)) else None
            for idx, dev in enumerate(sd.query_devices()):
                if int(dev.get("max_output_channels", 0)) >= 2:
                    out.append({
                        "id": idx,
                        "name": str(dev["name"]),
                        "channels": int(dev["max_output_channels"]),
                        "samplerate": float(dev.get("default_samplerate", 44100.0)),
                        "is_default": bool(idx == default_out),
                    })
        except Exception:
            return []
        return out

    def list_midi_inputs(self) -> List[str]:
        if mido is None:
            return []
        try:
            return [str(p) for p in mido.get_input_names()]
        except Exception:
            return []

    def select_audio_device(self, dev_id: Optional[int], enable_native: bool = True) -> Dict[str, Any]:
        with self._lock:
            self.selected_audio_device = dev_id
            self.native_audio_enabled = bool(enable_native and sd is not None)
        return {
            "ok": True,
            "selected_audio_device": self.selected_audio_device,
            "native_audio_enabled": self.native_audio_enabled,
        }

    def open_midi_input(self, port_name: str) -> Dict[str, Any]:
        if mido is None:
            return {"ok": False, "error": "mido/python-rtmidi not installed"}
        try:
            if self._midi_in is not None:
                self._midi_in.close()
            def _on_msg(msg):
                try:
                    raw = list(msg.bytes())
                except Exception:
                    return
                if not raw:
                    return
                mtype = getattr(msg, "type", "")
                now_t = time.time()
                with self._lock:
                    self._midi_seq += 1
                    self._midi_queue.append({"seq": self._midi_seq, "bytes": raw, "port": port_name})
                    if len(self._midi_queue) > 128:
                        self._midi_queue = self._midi_queue[-128:]
                    if mtype == "note_on" and getattr(msg, "velocity", 0) > 0:
                        dt_ms = int(min(1800, max(40, (now_t - self._last_midi_ts) * 1000.0))) if self._last_midi_ts > 0 else 280
                        self._last_midi_ts = now_t
                        self.live_midi_notes.append(int(msg.note))
                        self.live_midi_events.append({
                            "midi": int(msg.note),
                            "dt_ms": dt_ms,
                            "vel": round(float(msg.velocity) / 127.0, 2),
                        })
                        if len(self.live_midi_notes) > 16:
                            self.live_midi_notes = self.live_midi_notes[-16:]
                        if len(self.live_midi_events) > 16:
                            self.live_midi_events = self.live_midi_events[-16:]
            self._midi_in = mido.open_input(port_name, callback=_on_msg)
            self.selected_midi_port = port_name
            return {"ok": True, "midi_port": port_name}
        except Exception as exc:
            return {"ok": False, "error": str(exc)}

    def poll_midi_events(self, since_seq: int = 0) -> Dict[str, Any]:
        with self._lock:
            evs = [e for e in self._midi_queue if e["seq"] > since_seq]
            return {"ok": True, "seq": self._midi_seq, "events": evs}

    def inject_midi_bytes(self, raw_bytes: List[int], port_name: str = "virtual") -> Dict[str, Any]:
        """Accept raw MIDI bytes (for automated testing or external OSC/MIDI bridges)."""
        if not raw_bytes:
            return {"ok": False, "error": "empty bytes"}
        status = raw_bytes[0] & 0xF0
        now_t = time.time()
        with self._lock:
            self._midi_seq += 1
            self._midi_queue.append({"seq": self._midi_seq, "bytes": list(raw_bytes), "port": port_name})
            if len(self._midi_queue) > 128:
                self._midi_queue = self._midi_queue[-128:]
            if status == 0x90 and len(raw_bytes) >= 3 and raw_bytes[2] > 0:
                dt_ms = int(min(1800, max(40, (now_t - self._last_midi_ts) * 1000.0))) if self._last_midi_ts > 0 else 280
                self._last_midi_ts = now_t
                self.live_midi_notes.append(int(raw_bytes[1]))
                self.live_midi_events.append({"midi": int(raw_bytes[1]), "dt_ms": dt_ms, "vel": round(raw_bytes[2] / 127.0, 2)})
                self.live_midi_notes = self.live_midi_notes[-16:]
                self.live_midi_events = self.live_midi_events[-16:]
            return {"ok": True, "seq": self._midi_seq}

    def play_wav_b64_natively(self, wav_b64: str) -> None:
        """Non-blocking native CoreAudio/WASAPI stereo playback when user selects a hardware DAC."""
        if not self.native_audio_enabled or sd is None:
            return
        try:
            raw = base64.b64decode(wav_b64)
            audio, sr = sf.read(io.BytesIO(raw), dtype="float32")
            sd.play(audio, sr, device=self.selected_audio_device, blocking=False)
        except Exception:
            pass

    @staticmethod
    def _decode_osc_packet(data: bytes) -> List[Dict[str, Any]]:
        """Zero-dependency RFC-compliant Open Sound Control (OSC 1.0) UDP packet parser."""
        def _read_str(buf: bytes, off: int):
            end = buf.find(b"\x00", off)
            if end < 0:
                return "", len(buf)
            s = buf[off:end].decode("utf-8", errors="ignore")
            nxt = (end + 4) & ~3
            return s, nxt

        if data.startswith(b"#bundle\x00"):
            out: List[Dict[str, Any]] = []
            off = 16
            while off + 4 <= len(data):
                sz = struct.unpack(">i", data[off:off + 4])[0]
                off += 4
                if sz <= 0 or off + sz > len(data):
                    break
                out.extend(DesktopHardwareBridge._decode_osc_packet(data[off:off + sz]))
                off += sz
            return out

        addr, off = _read_str(data, 0)
        if not addr.startswith("/"):
            return []
        tags, off = _read_str(data, off)
        args: List[Any] = []
        if tags.startswith(","):
            for t in tags[1:]:
                if t == "f" and off + 4 <= len(data):
                    args.append(float(struct.unpack(">f", data[off:off + 4])[0]))
                    off += 4
                elif t == "i" and off + 4 <= len(data):
                    args.append(int(struct.unpack(">i", data[off:off + 4])[0]))
                    off += 4
                elif t == "s":
                    sv, off = _read_str(data, off)
                    args.append(sv)
                elif t == "T":
                    args.append(1.0)
                elif t == "F":
                    args.append(0.0)
        return [{"addr": addr, "args": args}]

    def start_osc_udp(self, port: int = 9000) -> bool:
        if port <= 0:
            return False
        try:
            sock = socket.socket(socket.AF_INET, socket.SOCK_DGRAM)
            sock.setsockopt(socket.SOL_SOCKET, socket.SO_REUSEADDR, 1)
            sock.bind(("127.0.0.1", port))
            sock.settimeout(0.5)
            self._osc_sock = sock
            self.osc_port = int(sock.getsockname()[1])
        except Exception:
            self.osc_port = 0
            return False

        def _loop():
            while self._osc_sock is not None:
                try:
                    pkt, _ = self._osc_sock.recvfrom(4096)
                except socket.timeout:
                    continue
                except Exception:
                    break
                for msg in self._decode_osc_packet(pkt):
                    self.push_osc_message(msg["addr"], msg["args"])

        threading.Thread(target=_loop, daemon=True).start()
        return True

    def push_osc_message(self, addr: str, args: List[Any]) -> Dict[str, Any]:
        with self._lock:
            self._osc_seq += 1
            self._osc_queue.append({"seq": self._osc_seq, "addr": addr, "args": list(args)})
            if len(self._osc_queue) > 128:
                self._osc_queue = self._osc_queue[-128:]
            if addr == "/hypertone/note" and len(args) >= 1:
                m = int(round(float(args[0])))
                vel = float(args[1]) if len(args) > 1 else 0.85
                self.live_midi_notes.append(m)
                self.live_midi_events.append({"midi": m, "dt_ms": 220, "vel": round(vel, 2)})
                self.live_midi_notes = self.live_midi_notes[-16:]
                self.live_midi_events = self.live_midi_events[-16:]
            return {"ok": True, "seq": self._osc_seq}

    def poll_osc_events(self, since_seq: int = 0) -> Dict[str, Any]:
        with self._lock:
            evs = [e for e in self._osc_queue if e["seq"] > since_seq]
            return {"ok": True, "seq": self._osc_seq, "osc_port": self.osc_port, "events": evs}

    def capabilities(self) -> Dict[str, Any]:
        return {
            "ok": True,
            "app": "HYPERTONE DESKTOP",
            "platform": sys.platform,
            "native_audio_available": sd is not None,
            "native_audio_enabled": self.native_audio_enabled,
            "selected_audio_device": self.selected_audio_device,
            "audio_devices": self.list_audio_devices(),
            "native_midi_available": mido is not None,
            "midi_inputs": self.list_midi_inputs(),
            "selected_midi_port": self.selected_midi_port,
            "osc_udp_port": self.osc_port,
            "webview_available": webview is not None,
        }


def _inject_desktop_toolbar(studio_html: str, api_token: str) -> bytes:
    """Adds a sleek native Desktop Audio/MIDI device bar + per-session CSRF token injection."""
    bar = f"""
<div id="desktopHwBar" style="max-width:1380px;margin:0 auto 8px;padding:7px 12px;background:linear-gradient(180deg,#1c211a,#131712);border:1px solid #485042;border-radius:6px;display:flex;flex-wrap:wrap;gap:10px;align-items:center;font-family:'Courier New',monospace;font-size:11px;color:#d6d0be;">
  <strong style="color:#e0be78;">&#127911; HYPERTONE DESKTOP</strong>
  <span>Audio Out: <select id="dtAudioDev" style="background:#0f120e;color:#ebe6d8;border:1px solid #485043;border-radius:4px;padding:3px 7px;font-family:inherit;font-size:11px;"><option value="browser">Browser WebAudio (Default)</option></select></span>
  <span>Hardware MIDI: <select id="dtMidiDev" style="background:#0f120e;color:#ebe6d8;border:1px solid #485043;border-radius:4px;padding:3px 7px;font-family:inherit;font-size:11px;"><option value="">None / On-Screen Keys</option></select></span>
  <button type="button" id="dtRescanHw" style="background:#232920;color:#e0be78;border:1px solid #596152;border-radius:4px;padding:3px 7px;font-family:inherit;font-size:10px;font-weight:800;cursor:pointer;">&#8635; RESCAN HW</button>
  <span id="dtHwStatus" style="margin-left:auto;color:#4ade80;">Local Token Guard Active</span>
</div>
<script>
(function initDesktopHardenedBridge(){{
  const TOKEN = {json.dumps(api_token)};
  const _origFetch = window.fetch.bind(window);
  window.fetch = function(input, init) {{
    const opts = Object.assign({{}}, init || {{}});
    const hdrs = new Headers(opts.headers || {{}});
    hdrs.set("X-Hypertone-Token", TOKEN);
    opts.headers = hdrs;
    return _origFetch(input, opts);
  }};
  window.__HYPERTONE_NATIVE_AUDIO__ = false;
  let _midiSeq = 0, _midiPoller = null, _oscSeq = 0, _oscPoller = null;
  function startNativeMidiPoll() {{
    if (_midiPoller) return;
    _midiPoller = setInterval(async () => {{
      try {{
        const pr = await fetch("./api/midi_poll?since=" + _midiSeq);
        if (!pr.ok) return;
        const pj = await pr.json();
        if (pj.seq > _midiSeq) _midiSeq = pj.seq;
        (pj.events || []).forEach(ev => {{
          if (window.__HYPERTONE_MIDI_IN__) window.__HYPERTONE_MIDI_IN__(ev.bytes, ev.port || "NativeMIDI");
        }});
      }} catch (_) {{}}
    }}, 45);
  }}
  function startOscPoll(port) {{
    if (_oscPoller || !port) return;
    document.getElementById("dtHwStatus").textContent = `Token Guard + OSC UDP :${{port}} Live`;
    _oscPoller = setInterval(async () => {{
      try {{
        const or = await fetch("./api/osc_poll?since=" + _oscSeq);
        if (!or.ok) return;
        const oj = await or.json();
        if (oj.seq > _oscSeq) _oscSeq = oj.seq;
        (oj.events || []).forEach(ev => {{
          if (window.__HYPERTONE_OSC_IN__) window.__HYPERTONE_OSC_IN__(ev.addr, ev.args);
        }});
      }} catch (_) {{}}
    }}, 50);
  }}
  async function loadHw() {{
    try {{
      const r = await fetch("./api/desktop_hw");
      if (!r.ok) return;
      const j = await r.json();
      const aSel = document.getElementById("dtAudioDev");
      const prevA = aSel.value;
      aSel.innerHTML = '<option value="browser">Browser WebAudio (Default)</option>';
      (j.audio_devices || []).forEach(d => {{
        const o = document.createElement("option");
        o.value = String(d.id);
        o.textContent = `${{d.name}}${{d.is_default ? ' ★' : ''}} (Native)`;
        aSel.appendChild(o);
      }});
      if (Array.from(aSel.options).some(o => o.value === prevA)) aSel.value = prevA;
      const mSel = document.getElementById("dtMidiDev");
      const prevM = mSel.value;
      mSel.innerHTML = '<option value="">None / On-Screen Keys</option>';
      (j.midi_inputs || []).forEach(p => {{
        const o = document.createElement("option"); o.value = p; o.textContent = p; mSel.appendChild(o);
      }});
      if (Array.from(mSel.options).some(o => o.value === prevM)) mSel.value = prevM;
      if (j.osc_udp_port) startOscPoll(j.osc_udp_port);
    }} catch (_) {{}}
  }}
  document.getElementById("dtAudioDev").addEventListener("change", async e => {{
    const v = e.target.value;
    window.__HYPERTONE_NATIVE_AUDIO__ = (v !== "browser");
    await fetch("./api/desktop_hw", {{
      method: "POST", headers: {{"Content-Type": "application/json"}},
      body: JSON.stringify({{ audio_device: v === "browser" ? null : parseInt(v, 10), native_audio: v !== "browser" }}),
    }});
    document.getElementById("dtHwStatus").textContent = v === "browser" ? "Browser WebAudio" : "Native CoreAudio/WASAPI Active (No Echo)";
  }});
  document.getElementById("dtMidiDev").addEventListener("change", async e => {{
    const v = e.target.value;
    if (!v) return;
    const mr = await fetch("./api/desktop_hw", {{
      method: "POST", headers: {{"Content-Type": "application/json"}},
      body: JSON.stringify({{ midi_port: v }}),
    }});
    const mj = await mr.json();
    document.getElementById("dtHwStatus").textContent = mj.ok ? ("CoreMIDI/WinMM: " + v) : ("MIDI err: " + mj.error);
    if (mj.ok) startNativeMidiPoll();
  }});
  document.getElementById("dtRescanHw").addEventListener("click", loadHw);
  loadHw();
}})();
</script>
"""
    if "<body>" in studio_html:
        return studio_html.replace("<body>", "<body>\n" + bar, 1).encode("utf-8")
    return (bar + studio_html).encode("utf-8")


def make_desktop_handler(bridge: DesktopHardwareBridge, html_bytes: bytes, api_token: str):
    class Handler(BaseHTTPRequestHandler):
        def log_message(self, fmt, *args):
            pass

        def _cors(self):
            origin = self.headers.get("Origin", "")
            if origin.startswith(("http://127.0.0.1:", "http://localhost:")):
                self.send_header("Access-Control-Allow-Origin", origin)
            self.send_header("Access-Control-Allow-Methods", "GET, POST, OPTIONS")
            self.send_header("Access-Control-Allow-Headers", "Content-Type, X-Hypertone-Token")
            self.send_header("X-Content-Type-Options", "nosniff")

        def _check_token(self) -> bool:
            tok = self.headers.get("X-Hypertone-Token", "")
            return bool(tok and secrets.compare_digest(tok, api_token))

        def _json(self, obj: Dict[str, Any], code: int = 200):
            out = json.dumps(obj).encode("utf-8")
            self.send_response(code)
            self._cors()
            self.send_header("Content-Type", "application/json")
            self.send_header("Cache-Control", "no-cache")
            self.send_header("Content-Length", str(len(out)))
            self.end_headers()
            self.wfile.write(out)

        def do_OPTIONS(self):
            self.send_response(204)
            self._cors()
            self.end_headers()

        def do_GET(self):
            path = self.path.split("?", 1)[0]
            if path in ("/", "/index.html"):
                self.send_response(200)
                self._cors()
                self.send_header("Content-Type", "text/html; charset=utf-8")
                self.send_header("Content-Length", str(len(html_bytes)))
                self.end_headers()
                self.wfile.write(html_bytes)
            elif path == "/api/health":
                self._json({"ok": True, "engine": "HYPERTONE DESKTOP", "platform": sys.platform})
            elif path == "/api/state":
                self._json({"ok": True, "state": bridge.last_state, "live_midi_notes": list(bridge.live_midi_notes)})
            elif path == "/api/desktop_hw":
                self._json(bridge.capabilities())
            elif path == "/api/midi_poll":
                qs = self.path.split("?", 1)[1] if "?" in self.path else ""
                since = 0
                for kv in qs.split("&"):
                    if kv.startswith("since="):
                        try:
                            since = int(kv.split("=", 1)[1])
                        except Exception:
                            since = 0
                self._json(bridge.poll_midi_events(since))
            elif path == "/api/osc_poll":
                qs = self.path.split("?", 1)[1] if "?" in self.path else ""
                since = 0
                for kv in qs.split("&"):
                    if kv.startswith("since="):
                        try:
                            since = int(kv.split("=", 1)[1])
                        except Exception:
                            since = 0
                self._json(bridge.poll_osc_events(since))
            else:
                self._json({"error": f"Unknown GET: {path}"}, 404)

        def do_POST(self):
            path = self.path.split("?", 1)[0]
            if not self._check_token():
                self._json({"ok": False, "error": "Missing or invalid X-Hypertone-Token"}, 403)
                return
            n = int(self.headers.get("Content-Length", "0"))
            body = self.rfile.read(n) if n > 0 else b"{}"
            try:
                req = json.loads(body.decode("utf-8"))
            except Exception as exc:
                self._json({"ok": False, "error": str(exc)}, 400)
                return

            if path.endswith("/api/render_phrase"):
                if bridge.live_midi_notes and not req.get("userKeys"):
                    req["userKeys"] = list(bridge.live_midi_notes[-8:])
                if bridge.live_midi_events and not req.get("userEvents"):
                    req["userEvents"] = list(bridge.live_midi_events[-12:])
                # Record normalized state for METAPAINTER Audio-Visual Sync!
                for k in ("hostW", "nestW", "nestAmt", "hit", "edgy", "live", "relax", "bpm", "qaMode"):
                    if k in req:
                        bridge.last_state[k] = req[k]
                res = bridge.engine.render_4bar_phrase(req)
                if bridge.native_audio_enabled and "wav_b64" in res:
                    bridge.play_wav_b64_natively(res["wav_b64"])
                self._json(res)
            elif path.endswith("/api/ingest_music"):
                try:
                    raw = base64.b64decode(req["data_b64"])
                    res = bridge.engine.ingest_music(req.get("filename", "upload.mid"), raw, mode=req.get("mode", "new_pot"))
                    self._json(res)
                except Exception as exc:
                    self._json({"ok": False, "error": str(exc)}, 400)
            elif path.endswith("/api/midi_inject"):
                raw_b = req.get("bytes") or []
                self._json(bridge.inject_midi_bytes([int(x) & 0xFF for x in raw_b], str(req.get("port", "virtual"))))
            elif path.endswith("/api/desktop_hw"):
                out: Dict[str, Any] = {"ok": True}
                if "native_audio" in req or "audio_device" in req:
                    out.update(bridge.select_audio_device(req.get("audio_device"), bool(req.get("native_audio", False))))
                if req.get("midi_port"):
                    out.update(bridge.open_midi_input(str(req["midi_port"])))
                self._json(out)
            else:
                self._json({"error": f"Unknown POST: {path}"}, 404)

    return Handler


def _find_free_port(preferred: int) -> int:
    with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as s:
        if s.connect_ex(("127.0.0.1", preferred)) != 0:
            return preferred
    with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as s:
        s.bind(("127.0.0.1", 0))
        return int(s.getsockname()[1])


def main():
    ap = argparse.ArgumentParser(description="HYPERTONE DESKTOP — Native macOS/Windows/Linux Studio App")
    ap.add_argument("--host", default="127.0.0.1")
    ap.add_argument("--port", type=int, default=8768)
    ap.add_argument("--osc-port", type=int, default=9000, help="Open Sound Control UDP port (0 to disable)")
    ap.add_argument("--headless", action="store_true", help="Serve HTTP only without opening a GUI window")
    ap.add_argument("--browser", action="store_true", help="Open in system web browser instead of pywebview")
    args = ap.parse_args()

    port = _find_free_port(args.port) if not args.headless else args.port
    api_token = secrets.token_urlsafe(24)
    engine = HSS.HypertoneStudioEngine()
    bridge = DesktopHardwareBridge(engine)
    if args.osc_port > 0:
        bridge.start_osc_udp(args.osc_port)
    html_bytes = _inject_desktop_toolbar(HSS.build_studio_html(engine), api_token)

    srv = ThreadingHTTPServer((args.host, port), make_desktop_handler(bridge, html_bytes, api_token))
    url = f"http://{args.host}:{port}/"
    print(f"=== HYPERTONE DESKTOP READY ON {url} ===", flush=True)

    if args.headless:
        try:
            srv.serve_forever()
        except KeyboardInterrupt:
            srv.server_close()
        return

    th = threading.Thread(target=srv.serve_forever, daemon=True)
    th.start()

    if webview is not None and not args.browser:
        webview.create_window("HYPERTONE STUDIO — Self-Abstracted Synthesizer", url, width=1360, height=900, min_size=(960, 680))
        webview.start()
        srv.shutdown()
    else:
        webbrowser.open(url)
        try:
            while True:
                time.sleep(0.5)
        except KeyboardInterrupt:
            srv.shutdown()


if __name__ == "__main__":
    main()
