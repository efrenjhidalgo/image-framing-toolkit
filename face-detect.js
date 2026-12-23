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
    ort.env.wasm.numThreads = 1;         // threads need cross-origin isolation, which static hosts lack
    session = ort.InferenceSession.create(new URL(MODEL, document.baseURI).href, { executionProviders: ["wasm"] });
    session.catch(() => { session = null; });        // a failed load can be retried on the next photo
    return session;
  }

  // Run the network on the image scaled so its longest side is `side`, padded to 640 x 640.
  async function detectAt(img, iw, ih, side) {
    const scale = Math.min(1, side / Math.max(iw, ih));
    const sw = Math.max(1, Math.round(iw * scale)), sh = Math.max(1, Math.round(ih * scale));
    const canvas = Object.assign(document.createElement("canvas"), { width: SIZE, height: SIZE });
    const ctx = canvas.getContext("2d", { willReadFrequently: true });
    ctx.fillStyle = "#000"; ctx.fillRect(0, 0, SIZE, SIZE);
    ctx.imageSmoothingQuality = "high";
    ctx.drawImage(img, 0, 0, sw, sh);
    const rgba = ctx.getImageData(0, 0, SIZE, SIZE).data, n = SIZE * SIZE;
    const input = new Float32Array(3 * n);              // NCHW, BGR, 0..255: what OpenCV feeds it
    for (let i = 0; i < n; i++) {
      input[i] = rgba[4 * i + 2]; input[n + i] = rgba[4 * i + 1]; input[2 * n + i] = rgba[4 * i];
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
