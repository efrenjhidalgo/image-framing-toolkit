// Browser face detection with YuNet, through the vendored ONNX Runtime Web.
// Mirrors detect_faces() in crop_presets.py: same model, same thresholds, same
// head estimate. Exposes window.YuNet.detect(image) -> [{cx, top, chin, eye, score}],
// in source pixels, ordered left to right.
(() => {
  "use strict";
  const MODEL = "models/yunet_n_640_640.onnx", ORT_DIR = "vendor/ort/";
  const SIZE = 640;                      // the model's fixed input: 640 x 640
  const DETECT_SIDES = [640, 320];       // longest side tried, in order, until a face is found
  const SCORE_THRESHOLD = 0.7, NMS_THRESHOLD = 0.3, STRIDES = [8, 16, 32];
  const CROWN_FROM_EYES = 1.0;           // keep in sync with crop_presets.py

  let session = null;
  async function load() {
    if (session) return session;
    if (!window.ort) throw new Error("ONNX Runtime did not load (vendor/ort/ort.wasm.min.js)");
    ort.env.wasm.wasmPaths = new URL(ORT_DIR, document.baseURI).href;
    ort.env.wasm.numThreads = crossOriginIsolated ? Math.min(4, navigator.hardwareConcurrency || 1) : 1;   // threads need cross-origin isolation: see coi-sw.js
    session = ort.InferenceSession.create(new URL(MODEL, document.baseURI).href, { executionProviders: ["wasm"] });
    session.catch(() => { session = null; });        // a failed load can be retried on the next photo
    return session;
  }

  const MAX_FULL_CANVAS = 16e6;          // pixels; above this some browsers refuse the canvas (iOS Safari)
  const roundEven = v => { const r = Math.round(v); return Math.abs(v % 1) === 0.5 && r % 2 ? r - 1 : r; };   // cv2's rounding

  // One axis of OpenCV's INTER_AREA: for each output pixel, the source pixels it covers and their weights.
  // `step` is source pixels per output pixel; cv2.resize(fx=, fy=) uses 1/fx on both axes, not sn/dn.
  function areaTable(sn, dn, step) {
    const scale = step, tab = [];
    for (let d = 0; d < dn; d++) {
      const f1 = d * scale, f2 = f1 + scale, cell = Math.min(scale, sn - f1), cover = [];
      const s2 = Math.min(Math.floor(f2), sn - 1), s1 = Math.min(Math.ceil(f1), s2);
      if (s1 - f1 > 1e-3) cover.push([s1 - 1, (s1 - f1) / cell]);
      for (let x = s1; x < s2; x++) cover.push([x, 1 / cell]);
      if (f2 - s2 > 1e-3) cover.push([s2, Math.min(Math.min(f2 - s2, 1), cell) / cell]);
      tab.push(cover);
    }
    return tab;
  }
  // Area-average RGBA pixels down to sw x sh, as cv2.resize(..., INTER_AREA) does. Returns rounded RGB.
  function areaResize(rgba, iw, ih, sw, sh, step) {
    const tx = areaTable(iw, sw, step), ty = areaTable(ih, sh, step);
    const rows = new Float32Array(ih * sw * 3), out = new Float32Array(sw * sh * 3);
    for (let y = 0; y < ih; y++) for (let x = 0; x < sw; x++) {
      let r = 0, g = 0, b = 0;
      for (const [sx, wgt] of tx[x]) { const i = 4 * (y * iw + sx); r += rgba[i] * wgt; g += rgba[i + 1] * wgt; b += rgba[i + 2] * wgt; }
      const o = 3 * (y * sw + x); rows[o] = r; rows[o + 1] = g; rows[o + 2] = b;
    }
    for (let y = 0; y < sh; y++) for (let x = 0; x < sw; x++) {
      let r = 0, g = 0, b = 0;
      for (const [sy, wgt] of ty[y]) { const i = 3 * (sy * sw + x); r += rows[i] * wgt; g += rows[i + 1] * wgt; b += rows[i + 2] * wgt; }
      const o = 3 * (y * sw + x); out[o] = Math.round(r); out[o + 1] = Math.round(g); out[o + 2] = Math.round(b);
    }
    return out;
  }
  // The photo at sw x sh as RGB. Resampled the way the CLI does it, so both detectors see the same pixels;
  // photos too large for a full-size canvas fall back to the browser's own scaling.
  function scaledPixels(img, iw, ih, sw, sh, step) {
    const exact = sw === iw && sh === ih, viaCanvas = !exact && iw * ih > MAX_FULL_CANVAS;
    const cw = exact || viaCanvas ? sw : iw, ch = exact || viaCanvas ? sh : ih;
    const canvas = Object.assign(document.createElement("canvas"), { width: cw, height: ch });
    const ctx = canvas.getContext("2d", { willReadFrequently: true });
    ctx.imageSmoothingQuality = "high";
    ctx.drawImage(img, 0, 0, cw, ch);
    const rgba = ctx.getImageData(0, 0, cw, ch).data;
    if (!exact && !viaCanvas) return areaResize(rgba, iw, ih, sw, sh, step);
    const rgb = new Float32Array(sw * sh * 3);
    for (let i = 0; i < sw * sh; i++) { rgb[3 * i] = rgba[4 * i]; rgb[3 * i + 1] = rgba[4 * i + 1]; rgb[3 * i + 2] = rgba[4 * i + 2]; }
    return rgb;
  }

  // Run the network on the image scaled so its longest side is `side`, padded with black to 640 x 640.
  async function detectAt(img, iw, ih, side) {
    const scale = Math.min(1, side / Math.max(iw, ih));
    const sw = Math.max(1, roundEven(iw * scale)), sh = Math.max(1, roundEven(ih * scale));
    const rgb = scaledPixels(img, iw, ih, sw, sh, 1 / scale), n = SIZE * SIZE;
    const input = new Float32Array(3 * n);              // NCHW, BGR, 0..255: what OpenCV feeds it
    for (let y = 0; y < sh; y++) for (let x = 0; x < sw; x++) {
      const i = y * SIZE + x, o = 3 * (y * sw + x);
      input[i] = rgb[o + 2]; input[n + i] = rgb[o + 1]; input[2 * n + i] = rgb[o];
    }
    const s = await load();
    const out = await s.run({ [s.inputNames[0]]: new ort.Tensor("float32", input, [1, 3, SIZE, SIZE]) });

    const found = [];
    for (const stride of STRIDES) {
      const cols = SIZE / stride, rows = SIZE / stride;
      const cls = out[`cls_${stride}`].data, obj = out[`obj_${stride}`].data;
      const box = out[`bbox_${stride}`].data, kps = out[`kps_${stride}`].data;
      for (let r = 0; r < rows; r++) for (let c = 0; c < cols; c++) {
        const i = r * cols + c;
        const score = Math.sqrt(Math.min(1, Math.max(0, cls[i])) * Math.min(1, Math.max(0, obj[i])));
        if (score < SCORE_THRESHOLD) continue;
        const w = Math.exp(box[4 * i + 2]) * stride, h = Math.exp(box[4 * i + 3]) * stride;
        const x = (c + box[4 * i]) * stride - w / 2, y = (r + box[4 * i + 1]) * stride - h / 2;
        const eye = ((kps[10 * i + 1] + r) + (kps[10 * i + 3] + r)) * stride / 2;   // mean of the two eyes
        found.push({ x, y, w, h, eye, score });
      }
    }
    found.sort((a, b) => b.score - a.score);            // non-maximum suppression
    const keep = [];
    for (const f of found) {
      const overlaps = keep.some(k => {
        const ix = Math.max(0, Math.min(f.x + f.w, k.x + k.w) - Math.max(f.x, k.x));
        const iy = Math.max(0, Math.min(f.y + f.h, k.y + k.h) - Math.max(f.y, k.y));
        return ix * iy / (f.w * f.h + k.w * k.h - ix * iy) > NMS_THRESHOLD;
      });
      if (!overlaps) keep.push(f);
    }
    return keep.map(f => {
      const y = f.y / scale, fh = f.h / scale, chin = y + fh;
      let eye = f.eye / scale;
      if (!(y < eye && eye < chin)) eye = y + 0.4 * fh;
      return { cx: (f.x + f.w / 2) / scale, top: Math.min(y, eye - CROWN_FROM_EYES * (chin - eye)), chin, eye,
               score: Math.round(f.score * 1000) / 1000 };
    }).sort((a, b) => a.cx - b.cx);
  }

  async function detect(img) {
    const iw = img.naturalWidth || img.width, ih = img.naturalHeight || img.height;
    for (const side of DETECT_SIDES) {
      const faces = await detectAt(img, iw, ih, side);
      if (faces.length) return faces;
    }
    return [];
  }
  window.YuNet = { detect, load };
})();
