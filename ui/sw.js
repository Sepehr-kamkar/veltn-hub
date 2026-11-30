/* Veltn Core Minimal LAN PWA Service Worker */
self.addEventListener('install', (event) => {
  self.skipWaiting();
});
self.addEventListener('activate', (event) => {
  event.waitUntil(self.clients.claim());
});
self.addEventListener('fetch', (event) => {
  /* Network-first pass-through so live local inference and APIs are never stale */
  event.respondWith(fetch(event.request));
});
