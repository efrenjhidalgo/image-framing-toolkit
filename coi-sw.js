// Service worker that makes the page "cross-origin isolated", which browsers require before
// WebAssembly may use threads. GitHub Pages cannot send the two headers itself, so this adds them
// to every response of this site. It caches nothing and contacts no other host.
// (Same idea as the MIT-licensed coi-serviceworker by Guido Zuidhof; written here from scratch.)
self.addEventListener("install", () => self.skipWaiting());
self.addEventListener("activate", event => event.waitUntil(self.clients.claim()));
self.addEventListener("fetch", event => {
  const request = event.request;
  if (request.cache === "only-if-cached" && request.mode !== "same-origin") return;
  event.respondWith(fetch(request).then(response => {
    if (response.status === 0) return response;
    const headers = new Headers(response.headers);
    headers.set("Cross-Origin-Opener-Policy", "same-origin");
    headers.set("Cross-Origin-Embedder-Policy", "require-corp");
    headers.set("Cross-Origin-Resource-Policy", "same-origin");
    return new Response(response.body, { status: response.status, statusText: response.statusText, headers });
  }));
});
