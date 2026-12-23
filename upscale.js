// Optional 2x upscaling with FSRCNN, through the vendored ONNX Runtime Web.
// Mirrors upscale_2x() in crop_presets.py step for step: same model, same colour maths,
// same tiling. Exposes window.Upscaler.upscale(ImageData) -> Promise<ImageData> at twice the size.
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

  // Bilinear 2x of one plane (pixel centres, edges clamped): along x, then along y.
  function double(src, w, h) {
    const wide = new Float32Array(2 * w * h), out = new Float32Array(4 * w * h);
    for (let y = 0; y < h; y++) for (let x = 0; x < w; x++) {
      const v = src[y * w + x], prev = src[y * w + Math.max(x - 1, 0)], next = src[y * w + Math.min(x + 1, w - 1)];
      wide[y * 2 * w + 2 * x] = 0.75 * v + 0.25 * prev; wide[y * 2 * w + 2 * x + 1] = 0.75 * v + 0.25 * next;
    }
    const W = 2 * w;
    for (let y = 0; y < h; y++) for (let x = 0; x < W; x++) {
      const v = wide[y * W + x], prev = wide[Math.max(y - 1, 0) * W + x], next = wide[Math.min(y + 1, h - 1) * W + x];
      out[2 * y * W + x] = 0.75 * v + 0.25 * prev; out[(2 * y + 1) * W + x] = 0.75 * v + 0.25 * next;
    }
    return out;
  }

  async function upscale(image) {
    const s = await load(), w = image.width, h = image.height, px = image.data, n = w * h, W = 2 * w, H = 2 * h;
    const y = new Float32Array(n), cb = new Float32Array(n), cr = new Float32Array(n), a = new Float32Array(n);
    let opaque = true;
    for (let i = 0; i < n; i++) {
      const r = px[4 * i], g = px[4 * i + 1], b = px[4 * i + 2];
      y[i] = 0.299 * r + 0.587 * g + 0.114 * b;
      cb[i] = (b - y[i]) * 0.564 + 128; cr[i] = (r - y[i]) * 0.713 + 128;
      a[i] = px[4 * i + 3]; if (a[i] !== 255) opaque = false;
    }
    // The model sharpens luma only. Tiles overlap by PAD, which is wider than the network's reach,
    // so the result is the same as running the whole image at once.
    const y2 = new Float32Array(W * H);
    for (let ty = 0; ty < h; ty += TILE) for (let tx = 0; tx < w; tx += TILE) {
      const y0 = Math.max(0, ty - PAD), y1 = Math.min(h, ty + TILE + PAD), x0 = Math.max(0, tx - PAD), x1 = Math.min(w, tx + TILE + PAD);
      const tw = x1 - x0, th = y1 - y0, tile = new Float32Array(tw * th);
      for (let r = 0; r < th; r++) for (let c = 0; c < tw; c++) tile[r * tw + c] = y[(y0 + r) * w + x0 + c] / 255;
      const out = (await s.run({ y: new ort.Tensor("float32", tile, [1, 1, th, tw]) })).y2x.data;
      const keepW = Math.min(TILE, w - tx), keepH = Math.min(TILE, h - ty);
      for (let r = 0; r < 2 * keepH; r++) for (let c = 0; c < 2 * keepW; c++)
        y2[(2 * ty + r) * W + 2 * tx + c] = out[(2 * (ty - y0) + r) * 2 * tw + 2 * (tx - x0) + c] * 255;
    }
    const cb2 = double(cb, w, h), cr2 = double(cr, w, h), a2 = opaque ? null : double(a, w, h);
    const result = new ImageData(W, H), o = result.data;      // a clamped array: it rounds and clips on assignment
    for (let i = 0; i < W * H; i++) {
      const r = y2[i] + (cr2[i] - 128) / 0.713, b = y2[i] + (cb2[i] - 128) / 0.564;
      const g = (y2[i] - 0.299 * r - 0.114 * b) / 0.587;
      o[4 * i] = Math.floor(r + 0.5); o[4 * i + 1] = Math.floor(g + 0.5); o[4 * i + 2] = Math.floor(b + 0.5);
      o[4 * i + 3] = a2 ? Math.floor(a2[i] + 0.5) : 255;
    }
    return result;
  }
  window.Upscaler = { upscale, load };
})();
