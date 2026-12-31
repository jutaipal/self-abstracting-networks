const CACHE_NAME = "hypertone-pwa-v1";
const ASSETS = ["./", "./index.html", "./manifest.json", "./icon.svg", "./hypertone_bundle.json"];

self.addEventListener("install", (ev) => {
  ev.waitUntil(caches.open(CACHE_NAME).then((c) => c.addAll(ASSETS)).then(() => self.skipWaiting()));
});

self.addEventListener("activate", (ev) => {
  ev.waitUntil(
    caches.keys().then((keys) => Promise.all(keys.filter((k) => k !== CACHE_NAME).map((k) => caches.delete(k))))
      .then(() => self.clients.claim())
  );
});

self.addEventListener("fetch", (ev) => {
  if (ev.request.method !== "GET") return;
  ev.respondWith(
    caches.match(ev.request).then((cached) => cached || fetch(ev.request).then((resp) => {
      if (resp && resp.ok && ev.request.url.startsWith(self.location.origin)) {
        const clone = resp.clone();
        caches.open(CACHE_NAME).then((c) => c.put(ev.request, clone));
      }
      return resp;
    }).catch(() => cached))
  );
});
