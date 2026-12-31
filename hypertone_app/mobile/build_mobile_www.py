#!/usr/bin/env python3
"""Builds the unified touch-ready Offline PWA + Capacitor `hypertone_app/www/index.html`
from our verified `hypertone_mki_synthesizer.html` + shared `hypertone_bundle.json`."""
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
<meta name="theme-color" content="#242922" />
<link rel="manifest" href="./manifest.json" />
<link rel="apple-touch-icon" href="./icon.svg" />
<style>
  html, body { touch-action: manipulation; -webkit-tap-highlight-color: transparent; padding-top: env(safe-area-inset-top); }
  @media (pointer: coarse) {
    input[type="range"] { min-height: 28px !important; }
    button { min-height: 36px !important; }
  }
</style>
"""
    sw_script = """
<script>
if ("serviceWorker" in navigator && (location.protocol === "https:" || location.hostname === "localhost" || location.hostname === "127.0.0.1")) {
  window.addEventListener("load", () => navigator.serviceWorker.register("./sw.js").catch(() => {}));
}
</script>
"""
    html = html.replace("</head>", pwa_head + "</head>", 1)
    html = html.replace("</body>", sw_script + "</body>", 1)
    out_p = os.path.join(WWW_DIR, "index.html")
    with open(out_p, "w", encoding="utf-8") as f:
        f.write(html)
    print(f"Built unified Mobile/PWA index.html -> {out_p} ({len(html) / 1024:.1f} KB)")


if __name__ == "__main__":
    main()
