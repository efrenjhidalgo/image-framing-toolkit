// Optional upscaling with FSRCNN x2, through the vendored ONNX Runtime Web.
// Mirrors upscale_2x() in crop_presets.py step for step: same model, same colour maths,
// same tiling. Exposes window.Upscaler.upscale(ImageData, onProgress) -> Promise<ImageData>
// at twice the size. 4x is two calls; framing-dashboard.html decides how many (upscalePasses).
(() => {
  "use strict";
  const MODEL = "vendor/fsrcnn/FSRCNN_x2.onnx", ORT_DIR = "vendor/ort/";
  const TILE = 256, PAD = 8;             // keep in sync with UPSCALE_TILE / UPSCALE_PAD in crop_presets.py

  let session = null;
  function load() {
    if (session) return session;
    if (!window.ort) return Promise.reject(new Error("ONNX Runtime did not load (vendor/ort/ort.wasm.min.js)"));
    ort.env.wasm.wasmPaths = new URL(ORT_DIR, document.baseURI).href;
    ort.env.wasm.numThreads = 1;
    session = ort.InferenceSession.create(new URL(MODEL, document.baseURI).href, { executionProviders: ["wasm"] });
    session.catch(() => { session = null; });
    return session;
  }

  // Lets the page repaint (progress bars) without the throttling timers get in background tabs.
  const breathe = () => new Promise(done => { const ch = new MessageChannel(); ch.port1.onmessage = () => done(); ch.port2.postMessage(0); });

  // One plane doubled along x (pixel centres, edges clamped), a row at a time: row(r) is source
  // row r at twice the width. Three rows are kept, which is all the vertical step below needs,
  // so a whole doubled plane is never held in memory.
  function widened(src, w, h) {
    const kept = new Map();
    return r => {
      r = Math.min(Math.max(r, 0), h - 1);
      let row = kept.get(r);
      if (row) return row;
      if (kept.size >= 3) { const oldest = kept.keys().next().value; row = kept.get(oldest); kept.delete(oldest); }
      else row = new Float32Array(2 * w);
      for (let x = 0, o = r * w; x < w; x++) {
        const v = src[o + x], prev = src[o + Math.max(x - 1, 0)], next = src[o + Math.min(x + 1, w - 1)];
        row[2 * x] = 0.75 * v + 0.25 * prev; row[2 * x + 1] = 0.75 * v + 0.25 * next;
      }
      kept.set(r, row);
      return row;
    };
  }

  async function upscale(image, onProgress = () => {}) {
    const s = await load(), w = image.width, h = image.height, px = image.data, n = w * h, W = 2 * w, H = 2 * h;
    const y = new Float32Array(n), cb = new Float32Array(n), cr = new Float32Array(n);
    let a = null;
    for (let i = 0; i < n; i++) {
      const r = px[4 * i], g = px[4 * i + 1], b = px[4 * i + 2];
      y[i] = 0.299 * r + 0.587 * g + 0.114 * b;
      cb[i] = (b - y[i]) * 0.564 + 128; cr[i] = (r - y[i]) * 0.713 + 128;
      if (px[4 * i + 3] !== 255 && !a) { a = new Float32Array(n).fill(255); }
      if (a) a[i] = px[4 * i + 3];
    }
    // The model sharpens luma only. Tiles overlap by PAD, which is wider than the network's reach,
    // so the result is the same as running the whole image at once.
    const y2 = new Float32Array(W * H);
    const tiles = Math.ceil(h / TILE) * Math.ceil(w / TILE);
    let done = 0, last = performance.now();
    for (let ty = 0; ty < h; ty += TILE) for (let tx = 0; tx < w; tx += TILE) {
      const y0 = Math.max(0, ty - PAD), y1 = Math.min(h, ty + TILE + PAD), x0 = Math.max(0, tx - PAD), x1 = Math.min(w, tx + TILE + PAD);
      const tw = x1 - x0, th = y1 - y0, tile = new Float32Array(tw * th);
      for (let r = 0; r < th; r++) for (let c = 0; c < tw; c++) tile[r * tw + c] = y[(y0 + r) * w + x0 + c] / 255;
      const feed = new ort.Tensor("float32", tile, [1, 1, th, tw]);
      const result = await s.run({ y: feed });
      const out = result.y2x.data;
      const keepW = Math.min(TILE, w - tx), keepH = Math.min(TILE, h - ty);
      for (let r = 0; r < 2 * keepH; r++) for (let c = 0; c < 2 * keepW; c++)
        y2[(2 * ty + r) * W + 2 * tx + c] = out[(2 * (ty - y0) + r) * 2 * tw + 2 * (tx - x0) + c] * 255;
      result.y2x.dispose(); feed.dispose();                    // free the tile's buffers now, not at the next GC
      onProgress(++done / tiles);
      if (performance.now() - last > 60) { await breathe(); last = performance.now(); }
    }
    // Chroma and alpha: bilinear 2x, along x (widened) then along y, written straight into the result.
    const cbRow = widened(cb, w, h), crRow = widened(cr, w, h), aRow = a && widened(a, w, h);
    const result = new ImageData(W, H), o = result.data;      // a clamped array: it clips on assignment
    for (let sy = 0; sy < h; sy++) {
      for (let k = 0; k < 2; k++) {
        const near = sy + (k ? 1 : -1), Y = 2 * sy + k;
        const cb0 = cbRow(sy), cb1 = cbRow(near), cr0 = crRow(sy), cr1 = crRow(near), a0 = aRow && aRow(sy), a1 = aRow && aRow(near);
        for (let x = 0, i = Y * W; x < W; x++, i++) {
          const yy = y2[i], cbv = Math.fround(0.75 * cb0[x] + 0.25 * cb1[x]), crv = Math.fround(0.75 * cr0[x] + 0.25 * cr1[x]);
          const r = yy + (crv - 128) / 0.713, b = yy + (cbv - 128) / 0.564;
          const g = (yy - 0.299 * r - 0.114 * b) / 0.587;
          o[4 * i] = Math.floor(r + 0.5); o[4 * i + 1] = Math.floor(g + 0.5); o[4 * i + 2] = Math.floor(b + 0.5);
          o[4 * i + 3] = a0 ? Math.floor(0.75 * a0[x] + 0.25 * a1[x] + 0.5) : 255;
        }
      }
    }
    return result;
  }
  window.Upscaler = { upscale, load };
})();
