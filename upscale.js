// Restoration at 4x with realesr-general-x4v3, through the vendored ONNX Runtime Web.
// Mirrors restore_4x() in crop_presets.py step for step: same model, same tiles, same fades.
// Exposes window.Upscaler.restore(ImageData, onProgress) -> Promise<ImageData> at four times
// the size (RGB; alpha comes back as 255). framing-dashboard.html mixes it with a plain resize.
(() => {
  "use strict";
  const MODEL = "vendor/realesrgan/realesr-general-x4v3.onnx", ORT_DIR = "vendor/ort/";
  const TILE = 128, OVERLAP = 16;        // keep in sync with RESTORE_TILE / RESTORE_OVERLAP in crop_presets.py

  let session = null;
  function load() {
    if (session) return session;
    if (!window.ort) return Promise.reject(new Error("ONNX Runtime did not load (vendor/ort/ort.wasm.min.js)"));
    ort.env.wasm.wasmPaths = new URL(ORT_DIR, document.baseURI).href;
    ort.env.wasm.numThreads = crossOriginIsolated ? Math.min(4, navigator.hardwareConcurrency || 1) : 1;   // same line in face-detect.js; see coi-sw.js
    session = ort.InferenceSession.create(new URL(MODEL, document.baseURI).href, { executionProviders: ["wasm"] });
    session.catch(() => { session = null; });
    return session;
  }

  // Lets the page repaint (progress bars) without the throttling timers get in background tabs.
  const breathe = () => new Promise(done => { const ch = new MessageChannel(); ch.port1.onmessage = () => done(); ch.port2.postMessage(0); });

  // Where tiles begin along one axis: steps of TILE - OVERLAP, the last one pulled back to end at n.
  function tileStarts(n) {
    const starts = [0];
    while (starts[starts.length - 1] + TILE < n) starts.push(Math.min(starts[starts.length - 1] + TILE - OVERLAP, n - TILE));
    return starts;
  }
  const tileCount = (w, h) => tileStarts(w).length * tileStarts(h).length;

  // Each new tile is faded in over its overlap with what is already there: along a row of tiles
  // (into `strip`), then the finished row into the image. No tile edge is left showing.
  // `signal` (an AbortSignal) stops the work between two tiles with an error named "ExportCancelled".
  async function restore(image, onProgress = () => {}, signal = null) {
    const s = await load(), w = image.width, h = image.height, px = image.data, W = 4 * w, H = 4 * h;
    const fade = 4 * OVERLAP, ramp = Float32Array.from({ length: fade }, (_, k) => (k + 0.5) / fade);
    const result = new ImageData(W, H), out = result.data;
    const xs = tileStarts(w), ys = tileStarts(h), total = xs.length * ys.length;
    let done = 0;
    for (const ty of ys) {
      const th = Math.min(h, ty + TILE) - ty, SH = 4 * th;
      const strip = new Float32Array(SH * W * 3);
      for (const tx of xs) {
        const tw = Math.min(w, tx + TILE) - tx, n = tw * th, TW = 4 * tw, N = TW * SH;
        const input = new Float32Array(3 * n);
        for (let r = 0; r < th; r++) for (let c = 0; c < tw; c++) {
          const i = 4 * ((ty + r) * w + tx + c), o = r * tw + c;
          input[o] = px[i] / 255; input[n + o] = px[i + 1] / 255; input[2 * n + o] = px[i + 2] / 255;
        }
        const feed = new ort.Tensor("float32", input, [1, 3, th, tw]);
        const answer = await s.run({ image: feed });
        const tile = answer.restored.data;                       // channels first, 0..1
        for (let r = 0; r < SH; r++) for (let c = 0; c < TW; c++) {
          const o = (r * W + 4 * tx + c) * 3, t = r * TW + c;
          for (let ch = 0; ch < 3; ch++) {
            let v = Math.floor(Math.min(Math.max(tile[ch * N + t] * 255, 0), 255) + 0.5);
            if (tx > 0 && c < fade) v = Math.floor(strip[o + ch] * (1 - ramp[c]) + v * ramp[c] + 0.5);
            strip[o + ch] = v;
          }
        }
        answer.restored.dispose(); feed.dispose();               // free this tile's buffers now, not at the next GC
        onProgress(++done, total);
        await breathe();
        if (signal && signal.aborted) throw Object.assign(new Error("export cancelled"), { name: "ExportCancelled" });
      }
      for (let r = 0; r < SH; r++) for (let x = 0; x < W; x++) {
        const o = ((4 * ty + r) * W + x) * 4, t = (r * W + x) * 3, top = ty > 0 && r < fade;
        for (let ch = 0; ch < 3; ch++) out[o + ch] = top ? Math.floor(out[o + ch] * (1 - ramp[r]) + strip[t + ch] * ramp[r] + 0.5) : strip[t + ch];
        out[o + 3] = 255;
      }
    }
    return result;
  }
  window.Upscaler = { restore, load, tileCount };
})();
