#!/usr/bin/env python3
"""Builds the unified phone-first 4-Tab Mobile + Desktop Offline PWA (`hypertone_app/www/index.html`)
from `hypertone_mki_synthesizer.html` + shared `hypertone_bundle.json`.

Desktop (>860px): full vintage 5-bay studio synthesizer rack.
Mobile / iPhone / Android (<=860px or Compact toggle):
  - Sticky top mini-transport bar (PLAY/STOP, RESEED, live chord/bits badge, SELLOUT)
  - Sticky bottom native-style 4-tab dock (`A⊃B Mix` | `Console` | `Steer & Ops` | `Keys`)
  - Big thumb-friendly sliders, zero horizontal overflow, iOS safe-area insets, offline Service Worker!
"""
from __future__ import annotations

import os
import shutil

MOBILE_DIR = os.path.dirname(os.path.abspath(__file__))
APP_ROOT = os.path.dirname(MOBILE_DIR)
REPO_ROOT = os.path.dirname(APP_ROOT)

SRC_HTML = os.path.join(
    REPO_ROOT, "signed_recursive_autoseed", "results", "autoseed_manifold_instrument", "hypertone_mki_synthesizer.html"
)
BUNDLE_SRC = os.path.join(APP_ROOT, "core", "hypertone_bundle.json")
WWW_DIR = os.path.join(APP_ROOT, "www")


def main():
    os.makedirs(WWW_DIR, exist_ok=True)
    if os.path.exists(BUNDLE_SRC):
        shutil.copyfile(BUNDLE_SRC, os.path.join(WWW_DIR, "hypertone_bundle.json"))

    html = open(SRC_HTML, encoding="utf-8").read()
    pwa_head = """
<meta name="apple-mobile-web-app-capable" content="yes" />
<meta name="apple-mobile-web-app-status-bar-style" content="black-translucent" />
<meta name="apple-mobile-web-app-title" content="HYPERTONE" />
<meta name="theme-color" content="#1b1f1a" />
<link rel="manifest" href="./manifest.json" />
<link rel="apple-touch-icon" href="./icon.svg" />
<style>
  html, body {
    touch-action: manipulation;
    -webkit-tap-highlight-color: transparent;
    max-width: 100vw;
    overflow-x: hidden;
  }
  .ht-mob-bar, .ht-mob-dock { display: none; }

  @media (max-width: 860px) {
    body {
      padding: calc(56px + env(safe-area-inset-top)) 6px calc(74px + env(safe-area-inset-bottom)) !important;
    }
    .wood-cheek { display: none !important; }
    .cabinet { grid-template-columns: minmax(0, 1fr) !important; border-radius: 6px !important; }
    .chassis { padding: 8px !important; }
    .top-bar { display: none !important; }
    .grid-upper { display: block !important; }
    .ab-grid-6 { grid-template-columns: repeat(2, minmax(0, 1fr)) !important; gap: 6px !important; }
    .mixer-grid, .pots-grid-meta { grid-template-columns: repeat(2, minmax(0, 1fr)) !important; }
    .theory-grid { grid-template-columns: minmax(0, 1fr) !important; }
    .meters-row { grid-template-columns: repeat(3, minmax(0, 1fr)) !important; gap: 5px !important; }
    .nest-strip { grid-template-columns: minmax(0, 1fr) !important; }
    .vintage-foot { display: none !important; }

    /* Bigger thumb-friendly controls */
    input[type="range"] { min-height: 30px !important; }
    button.vbtn { min-height: 36px !important; padding: 6px 9px !important; font-size: 11px !important; }
    .kbd-wrap { overflow-x: auto !important; -webkit-overflow-scrolling: touch; padding-bottom: 6px; }
    .kbd-keys { min-width: 520px; height: 150px !important; }

    /* Sticky Top Mini-Transport Bar */
    .ht-mob-bar {
      display: flex !important;
      position: fixed; top: 0; left: 0; right: 0; z-index: 9999;
      padding: calc(6px + env(safe-area-inset-top)) 10px 6px;
      background: linear-gradient(180deg, #252b23, #171b16);
      border-bottom: 2px solid #485042;
      align-items: center; gap: 6px;
      font-family: "Courier New", monospace;
    }
    .ht-mob-bar .mbtn {
      background: #2b3328; color: #ebe6d8; border: 1px solid #596354; border-radius: 5px;
      padding: 7px 10px; font-family: inherit; font-size: 11px; font-weight: 900; cursor: pointer;
    }
    .ht-mob-bar .mbtn.play-on { background: #166534; border-color: #4ade80; color: #fff; }
    .ht-mob-bar .mbtn.sell { background: #7f1d1d; border-color: #ef4444; color: #fff; margin-left: auto; }
    .ht-mob-pill {
      font-size: 10px; color: #e0be78; font-weight: 800; white-space: nowrap;
      overflow: hidden; text-overflow: ellipsis; flex: 1; text-align: center;
    }

    /* Sticky Bottom 4-Tab Native Dock */
    .ht-mob-dock {
      display: grid !important; grid-template-columns: repeat(4, minmax(0, 1fr));
      position: fixed; bottom: 0; left: 0; right: 0; z-index: 9999;
      padding: 6px 6px calc(8px + env(safe-area-inset-bottom));
      background: #141813; border-top: 2px solid #485042; gap: 5px;
      font-family: "Courier New", monospace;
    }
    .ht-tab-btn {
      background: #1e231c; color: #b6b09f; border: 1px solid #353d31; border-radius: 6px;
      padding: 8px 4px; font-family: inherit; font-size: 10px; font-weight: 900; cursor: pointer;
      text-align: center;
    }
    .ht-tab-btn.active { background: #9b7a38; border-color: #e7ca88; color: #14120d; }

    /* Tab panel visibility */
    body.mob-tab-mix .grid-upper > .bay:nth-child(2),
    body.mob-tab-mix .grid-upper > .bay:nth-child(3),
    body.mob-tab-mix .theory-bay,
    body.mob-tab-mix .solo-deck { display: none !important; }

    body.mob-tab-console .grid-upper > .bay:nth-child(1),
    body.mob-tab-console .grid-upper > .bay:nth-child(3),
    body.mob-tab-console .theory-bay,
    body.mob-tab-console .solo-deck { display: none !important; }

    body.mob-tab-steer .grid-upper > .bay:nth-child(1),
    body.mob-tab-steer .grid-upper > .bay:nth-child(2),
    body.mob-tab-steer .solo-deck { display: none !important; }

    body.mob-tab-keys .grid-upper,
    body.mob-tab-keys .theory-bay { display: none !important; }
  }
</style>
"""

    mob_chrome = """
<div class="ht-mob-bar" id="htMobBar">
  <button type="button" class="mbtn" id="mobPlayBtn">&#9654; PLAY</button>
  <button type="button" class="mbtn" id="mobReseedBtn">&#8635;</button>
  <div class="ht-mob-pill" id="mobTelemetry">HYPERTONE · 2.58b</div>
  <button type="button" class="mbtn sell" id="mobSellBtn">&#9167; SELL</button>
</div>
<div class="ht-mob-dock" id="htMobDock">
  <button type="button" class="ht-tab-btn active" data-ht-tab="mix">A&#8835;B MIX</button>
  <button type="button" class="ht-tab-btn" data-ht-tab="console">CONSOLE</button>
  <button type="button" class="ht-tab-btn" data-ht-tab="steer">STEER &amp; OPS</button>
  <button type="button" class="ht-tab-btn" data-ht-tab="keys">KEYS</button>
</div>
"""

    sw_and_tabs_script = """
<script>
(function initHypertoneMobileUI(){
  document.body.classList.add("mob-tab-mix");
  const tabs = document.querySelectorAll(".ht-tab-btn");
  tabs.forEach(btn => btn.addEventListener("click", () => {
    const t = btn.dataset.htTab;
    document.body.classList.remove("mob-tab-mix", "mob-tab-console", "mob-tab-steer", "mob-tab-keys");
    document.body.classList.add("mob-tab-" + t);
    tabs.forEach(x => x.classList.toggle("active", x === btn));
    window.scrollTo({ top: 0, behavior: "smooth" });
  }));

  const mPlay = document.getElementById("mobPlayBtn");
  const mReseed = document.getElementById("mobReseedBtn");
  const mSell = document.getElementById("mobSellBtn");
  const mTel = document.getElementById("mobTelemetry");
  const origPlay = document.getElementById("btn-play");
  const origReseed = document.getElementById("btn-reseed");
  const origSell = document.getElementById("btn-sellout");

  if (mPlay && origPlay) {
    mPlay.addEventListener("click", () => origPlay.click());
    setInterval(() => {
      const playing = origPlay.textContent.includes("ON") || origPlay.classList.contains("lit-green") || origPlay.classList.contains("lit");
      mPlay.classList.toggle("play-on", playing);
      mPlay.innerHTML = playing ? "&#9209; STOP" : "&#9654; PLAY";
      const ch = document.getElementById("chord-readout");
      const bpn = document.getElementById("vu-bpn");
      if (mTel && ch && bpn) mTel.textContent = `${ch.textContent.split("·")[0].trim()} · ${bpn.textContent}`;
    }, 250);
  }
  if (mReseed && origReseed) mReseed.addEventListener("click", () => origReseed.click());
  if (mSell && origSell) mSell.addEventListener("click", () => origSell.click());

  if ("serviceWorker" in navigator && (location.protocol === "https:" || location.hostname === "localhost" || location.hostname === "127.0.0.1")) {
    window.addEventListener("load", () => navigator.serviceWorker.register("./sw.js").catch(() => {}));
  }
})();
</script>
"""
    html = html.replace("</head>", pwa_head + "</head>", 1)
    html = html.replace("<body>", "<body>\n" + mob_chrome, 1)
    html = html.replace("</body>", sw_and_tabs_script + "</body>", 1)
    out_p = os.path.join(WWW_DIR, "index.html")
    with open(out_p, "w", encoding="utf-8") as f:
        f.write(html)
    print(f"Built phone-first 4-Tab Mobile/PWA index.html -> {out_p} ({len(html) / 1024:.1f} KB)")


if __name__ == "__main__":
    main()
