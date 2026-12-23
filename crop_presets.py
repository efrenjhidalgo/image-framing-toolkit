#!/usr/bin/env python3
"""Crop portraits to the component presets in presets.json.

For each image the subject's head is located (OpenCV YuNet, or the --head
override), then every enabled preset is cropped so that:

  * the eye line sits at `eye_y` of the frame height,
  * the head centre sits at `target_x` of the frame width,
  * the head (crown to chin) fills `head_to_frame` of the frame height.

Each image gets its own folder:

  output/<slug>/original.<ext>          untouched copy of the source
  output/<slug>/<slug>__<component>__<W>x<H>__<alt-slug>.<ext>
  output/<slug>/alt-text.json           manifest: crop boxes + alt text
  output/<slug>/README.md               human-readable summary
  output/index.json                     every processed image

<alt-slug> is `pending-alt` until alt text is written into alt-text.json;
`--sync` then renames the files to match.

Examples:
  ./crop_presets.py photo.jpg
  ./crop_presets.py shots/*.jpg -p hero -p card --format webp
  ./crop_presets.py team.jpg --face 2              # 2nd face from the left
  ./crop_presets.py team.jpg --group               # frame everyone together
  ./crop_presets.py photo.jpg --head 812,140,610,372   # cx,top,chin[,eye_y]
  ./crop_presets.py --sync                         # rename files after alt-text edits
"""
from __future__ import annotations

import argparse
import json
import re
import shutil
import sys
import unicodedata
from pathlib import Path

from PIL import Image, ImageDraw, ImageOps

# ---- shared constants (keep in sync with framing-dashboard.html) -----------
HEAD_ASPECT = 0.75        # head width / head height, for safe-zone checks
DEFAULT_EYE = 0.50        # eye line, as a fraction down the head (crown->chin)
COPY_ZONE_Y = (0.15, 0.85)
COPY_ZONE_X_RIGHT = (0.50, 0.95)   # used when the subject is left of centre
COPY_ZONE_X_LEFT = (0.05, 0.50)    # used when the subject is right of centre
EYELINE_TOLERANCE = 0.04
DRIFT_TOLERANCE = 0.01
GROUP_PAD = 0.20          # group mode: padding each side, as a fraction of the group's width
ALT_SLUG_MAX = 60
PENDING = "pending-alt"
# ---- CLI only ---------------------------------------------------------------
CROWN_FROM_EYES = 1.0     # crown sits this many eye-to-chin distances above the eyes
DETECT_SIDES = (640, 1280, 320)    # longest side tried, in order, until a face is found
SCORE_THRESHOLD = 0.7
AUTO_GROUP_MIN = 0.6      # --group-auto keeps faces at least this tall relative to the tallest
SAFE_ZONES = ("none", "hero-copy", "eyeline-band", "circle-mask")
REQUIRED = ("width", "height", "eye_y", "target_x", "head_to_frame")
MANIFEST = "alt-text.json"
HERE = Path(__file__).resolve().parent
DEFAULT_MODEL = HERE / "models" / "yunet_n_640_640.onnx"
UPSCALE_MODEL = HERE / "vendor" / "realesrgan" / "realesr-general-x4v3.onnx"
UPSCALER = "realesr-general-x4v3"
RESTORE_TILE, RESTORE_OVERLAP = 128, 16   # keep in sync with TILE / OVERLAP in upscale.js
DEFAULT_DETAIL = 0.4                      # share of the model's output in a 2x / 4x crop
SCALES = (1, 2, 4)


# ---- names ------------------------------------------------------------------
def slugify(text: str, max_len: int | None = None) -> str:
    text = unicodedata.normalize("NFKD", text).encode("ascii", "ignore").decode()
    slug = re.sub(r"[^a-z0-9]+", "-", text.lower()).strip("-")
    if max_len and len(slug) > max_len:
        slug = slug[:max_len]
        if "-" in slug:
            slug = slug.rsplit("-", 1)[0]
        slug = slug.strip("-")
    return slug


def variation_filename(slug: str, component: str, width: int, height: int,
                       alt_text: str, ext: str) -> str:
    alt = slugify(alt_text or "", ALT_SLUG_MAX) or PENDING
    return f"{slug}__{slugify(component) or 'component'}__{width}x{height}__{alt}{ext}"


# ---- config -----------------------------------------------------------------
def load_presets(path: Path) -> dict:
    try:
        data = json.loads(path.read_text())
    except FileNotFoundError:
        sys.exit(f"error: config not found: {path}")
    except json.JSONDecodeError as e:
        sys.exit(f"error: {path} is not valid JSON: {e}")
    presets = data.get("presets")
    if not isinstance(presets, dict) or not presets:
        sys.exit(f"error: {path} has no 'presets' object")
    for name, p in presets.items():
        missing = [k for k in REQUIRED if k not in p]
        if missing:
            sys.exit(f"error: preset '{name}' is missing {', '.join(missing)}")
        if p["width"] <= 0 or p["height"] <= 0:
            sys.exit(f"error: preset '{name}' needs a positive width and height")
        for k in ("eye_y", "target_x", "head_to_frame"):
            if not 0 < p[k] < 1:
                sys.exit(f"error: preset '{name}': {k} must be between 0 and 1")
        if p.get("safe_zone", "none") not in SAFE_ZONES:
            sys.exit(f"error: preset '{name}': unknown safe_zone '{p['safe_zone']}' "
                     f"(expected one of {', '.join(SAFE_ZONES)})")
    return data


# ---- detection --------------------------------------------------------------
def detect_faces(img: Image.Image, model: Path) -> list[dict]:
    """Heads found by YuNet, in source pixels, ordered left to right."""
    import cv2
    import numpy as np

    if not hasattr(cv2, "FaceDetectorYN"):
        sys.exit("error: this OpenCV build has no FaceDetectorYN. "
                 "Run: pip install -r requirements.txt  or pass --head.")
    if not model.exists():
        sys.exit(f"error: YuNet model not found: {model}\n"
                 "       Restore models/yunet_n_640_640.onnx, pass --model, or pass --head.")

    bgr = cv2.cvtColor(np.asarray(img.convert("RGB")), cv2.COLOR_RGB2BGR)
    h, w = bgr.shape[:2]
    for side in DETECT_SIDES:
        scale = min(1.0, side / max(w, h))
        small = (cv2.resize(bgr, None, fx=scale, fy=scale, interpolation=cv2.INTER_AREA)
                 if scale < 1 else bgr)
        detector = cv2.FaceDetectorYN.create(
            str(model), "", (small.shape[1], small.shape[0]), SCORE_THRESHOLD, 0.3, 5000)
        _, found = detector.detect(small)
        if found is not None and len(found):
            break
    else:
        return []

    faces = []
    for row in found:
        x, y, fw, fh = (float(v) / scale for v in row[:4])
        eye = float(row[5] + row[7]) / 2 / scale       # mean of the two eye landmarks
        chin = y + fh
        if not y < eye < chin:                         # landmarks unusable
            eye = y + 0.4 * fh
        top = min(y, eye - CROWN_FROM_EYES * (chin - eye))
        faces.append({"cx": x + fw / 2, "top": top, "chin": chin, "eye": eye,
                      "score": round(float(row[14]), 3)})
    faces.sort(key=lambda f: f["cx"])
    return faces


def parse_head(text: str) -> dict:
    try:
        vals = [float(v) for v in text.split(",")]
    except ValueError:
        vals = []
    if len(vals) not in (3, 4):
        sys.exit("error: --head expects cx,top,chin[,eye_y] in source pixels")
    cx, top, chin = vals[:3]
    if chin <= top:
        sys.exit("error: --head chin must be below top")
    eye = vals[3] if len(vals) == 4 else top + DEFAULT_EYE * (chin - top)
    if not top < eye < chin:
        sys.exit("error: --head eye_y must sit between top and chin")
    return {"cx": cx, "top": top, "chin": chin, "eye": eye}


def group_head(members: list[dict]) -> dict:
    """One synthetic subject covering several heads (mirrored as groupHead in the dashboard)."""
    def median(vals):
        vals = sorted(vals)
        mid = len(vals) // 2
        return vals[mid] if len(vals) % 2 else (vals[mid - 1] + vals[mid]) / 2
    x0 = min(f["cx"] - HEAD_ASPECT * (f["chin"] - f["top"]) / 2 for f in members)
    x1 = max(f["cx"] + HEAD_ASPECT * (f["chin"] - f["top"]) / 2 for f in members)
    return {
        "cx": (x0 + x1) / 2,                               # centre of the cluster
        "top": min(f["top"] for f in members),             # highest crown
        "chin": max(f["chin"] for f in members),           # lowest chin
        "eye": median([f["eye"] for f in members]),        # median eye line
        "x0": x0, "x1": x1,                                # union of the head boxes
        "scale_h": median([f["chin"] - f["top"] for f in members]),   # typical head height
        "group": True, "count": len(members),
    }


# ---- framing maths (mirrored in framing-dashboard.html) ---------------------
def compute_crop(img_w: int, img_h: int, head: dict | None, preset: dict) -> dict:
    """Return {'box': (l, t, r, b), 'achieved': {...}, 'warnings': [...]}."""
    aspect = preset["width"] / preset["height"]
    warnings: list[str] = []

    if head is None:
        ch = min(img_h, img_w / aspect)
        cw = ch * aspect
        left, top = (img_w - cw) / 2, (img_h - ch) / 2
        warnings.append("no head located: centre crop used")
        achieved = None
    else:
        head_h = head.get("scale_h", head["chin"] - head["top"])
        ch = head_h / preset["head_to_frame"]
        if head.get("group"):
            # Grow the frame until the padded group fits around target_x / eye_y.
            half = (head["x1"] - head["x0"]) * (0.5 + GROUP_PAD)
            ch = max(ch,
                     half / min(preset["target_x"], 1 - preset["target_x"]) / aspect,
                     (head["eye"] - head["top"]) / preset["eye_y"],
                     (head["chin"] - head["eye"]) / (1 - preset["eye_y"]))
        cw = ch * aspect
        fit = min(1.0, img_w / cw, img_h / ch)
        if fit < 1:
            cw, ch = cw * fit, ch * fit
            warnings.append(
                f"source too tight: head fills {head_h / ch:.2f} of the frame "
                f"(target {preset['head_to_frame']:.2f})")
        left = min(max(head["cx"] - preset["target_x"] * cw, 0), img_w - cw)
        top = min(max(head["eye"] - preset["eye_y"] * ch, 0), img_h - ch)
        achieved = {
            "eye_y": round((head["eye"] - top) / ch, 4),
            "target_x": round((head["cx"] - left) / cw, 4),
            "head_to_frame": round(head_h / ch, 4),
        }
        if abs(achieved["target_x"] - preset["target_x"]) > DRIFT_TOLERANCE:
            warnings.append(
                f"not enough room at the sides: head at x={achieved['target_x']:.2f} "
                f"(target {preset['target_x']:.2f})")
        if abs(achieved["eye_y"] - preset["eye_y"]) > DRIFT_TOLERANCE:
            warnings.append(
                f"not enough room above/below: eyes at y={achieved['eye_y']:.2f} "
                f"(target {preset['eye_y']:.2f})")
        if head.get("group") and (head["x0"] < left - 0.5 or head["x1"] > left + cw + 0.5
                                  or head["top"] < top - 0.5 or head["chin"] > top + ch + 0.5):
            warnings.append("group is cut off by the frame")
        warnings += check_safe_zone(preset, achieved, head, left, top, cw, ch)

    if ch < preset["height"] - 0.5:
        warnings.append(f"upscaled {preset['height'] / ch:.2f}x: source has too few pixels")

    l, t = int(round(left)), int(round(top))
    r = min(img_w, l + max(1, int(round(cw))))
    b = min(img_h, t + max(1, int(round(ch))))
    return {"box": (l, t, r, b), "achieved": achieved, "warnings": warnings}


def check_safe_zone(preset, achieved, head, left, top, cw, ch) -> list[str]:
    zone = preset.get("safe_zone", "none")
    head_h = head["chin"] - head["top"]
    # Head rectangle, normalised to the frame.
    hx0 = (head.get("x0", head["cx"] - HEAD_ASPECT * head_h / 2) - left) / cw
    hx1 = (head.get("x1", head["cx"] + HEAD_ASPECT * head_h / 2) - left) / cw
    hy0 = (head["top"] - top) / ch
    hy1 = (head["chin"] - top) / ch

    if zone == "hero-copy":
        zx0, zx1 = COPY_ZONE_X_RIGHT if preset["target_x"] < 0.5 else COPY_ZONE_X_LEFT
        zy0, zy1 = COPY_ZONE_Y
        if hx0 < zx1 and hx1 > zx0 and hy0 < zy1 and hy1 > zy0:
            return ["safe zone: head overlaps the hero copy area"]
    elif zone == "eyeline-band":
        if abs(achieved["eye_y"] - preset["eye_y"]) > EYELINE_TOLERANCE:
            return ["safe zone: eyes fall outside the shared eyeline band"]
    elif zone == "circle-mask":
        w, h = preset["width"], preset["height"]
        radius = min(w, h) / 2
        for nx in (hx0, hx1):
            for ny in (hy0, hy1):
                if ((nx - 0.5) * w) ** 2 + ((ny - 0.5) * h) ** 2 > radius ** 2:
                    return ["safe zone: head is clipped by the circle mask"]
    return []


# ---- analysis ---------------------------------------------------------------
def analyse(src: Path, args, presets: dict, chosen: list[str]) -> dict:
    with Image.open(src) as im:
        img = ImageOps.exif_transpose(im)   # boxes are in upright (as-viewed) pixels
        img.load()

    if args.head:
        faces = sorted((parse_head(h) for h in args.head), key=lambda f: f["cx"])
        source = "manual"
    else:
        faces = detect_faces(img, args.model)
        source = "detected"

    if not faces:
        head, source = None, "none"
    else:
        members = faces
        if args.group_auto:
            tallest = max(f["chin"] - f["top"] for f in faces)
            members = [f for f in faces if f["chin"] - f["top"] >= AUTO_GROUP_MIN * tallest]
        if (args.group or args.group_auto) and len(members) > 1:
            head, source = group_head(members), "group"
        else:
            if args.face is not None:
                if not 1 <= args.face <= len(faces):
                    sys.exit(f"error: --face {args.face}: {src} has {len(faces)} face(s)")
                pick = faces[args.face - 1]
            else:
                pick = max(faces, key=lambda f: f["chin"] - f["top"])
            members = [pick]
            head = {k: pick[k] for k in ("cx", "top", "chin", "eye")}
        for i, f in enumerate(faces, 1):
            f["index"], f["selected"] = i, any(f is m for m in members)
    return {
        "img": img, "head": head, "head_source": source, "faces": faces,
        "results": {n: compute_crop(img.width, img.height, head, presets[n]) for n in chosen},
    }


def rounded(d: dict | None) -> dict | None:
    return {k: (round(v, 1) if isinstance(v, float) else v) for k, v in d.items()} if d else None


# ---- writing ----------------------------------------------------------------
def save_image(img: Image.Image, path: Path, quality: int) -> None:
    ext = path.suffix.lower()
    if ext in (".jpg", ".jpeg"):
        if img.mode != "RGB":
            if "A" in img.getbands() or img.mode == "P":
                rgba = img.convert("RGBA")
                bg = Image.new("RGB", img.size, "white")
                bg.paste(rgba, mask=rgba.getchannel("A"))
                img = bg
            else:
                img = img.convert("RGB")
        img.save(path, quality=quality, optimize=True, progressive=True)
    elif ext == ".webp":
        img.save(path, quality=quality, method=6)
    else:
        img.save(path, optimize=True)


# ---- restoration at 2x / 4x (mirror of upscale.js and renderCrop) -----------------
_restorer = None


def tile_starts(n: int) -> list[int]:
    """Where tiles begin along one axis: steps of TILE - OVERLAP, the last one pulled back to end at n."""
    starts = [0]
    while starts[-1] + RESTORE_TILE < n:
        starts.append(min(starts[-1] + RESTORE_TILE - RESTORE_OVERLAP, n - RESTORE_TILE))
    return starts


def restore_4x(img: Image.Image) -> Image.Image:
    """The image at four times the size, through the restoration model (RGB only).

    Tiles overlap by RESTORE_OVERLAP pixels. Each new tile is faded in over that overlap, along
    a row and then between rows, so no tile edge shows. Mirror of Upscaler.restore.
    """
    global _restorer
    import numpy as np
    if _restorer is None:
        try:
            import onnxruntime as ort
        except ImportError:
            sys.exit("error: --scale 2 and 4 need onnxruntime. Run: pip install -r requirements.txt")
        if not UPSCALE_MODEL.exists():
            sys.exit(f"error: restoration model not found: {UPSCALE_MODEL}")
        _restorer = ort.InferenceSession(str(UPSCALE_MODEL), providers=["CPUExecutionProvider"])

    rgb = np.asarray(img.convert("RGB"), np.float32) / 255
    h, w = rgb.shape[:2]
    fade = 4 * RESTORE_OVERLAP
    ramp = ((np.arange(fade) + 0.5) / fade).astype(np.float32)
    out = np.empty((4 * h, 4 * w, 3), np.uint8)
    for ty in tile_starts(h):
        y1 = min(h, ty + RESTORE_TILE)
        strip = np.empty((4 * (y1 - ty), 4 * w, 3), np.float32)
        for tx in tile_starts(w):
            x1 = min(w, tx + RESTORE_TILE)
            tile = _restorer.run(None, {"image": rgb[ty:y1, tx:x1].transpose(2, 0, 1)[None]})[0][0]
            tile = np.floor(np.clip(tile.transpose(1, 2, 0) * 255, 0, 255) + 0.5)
            if tx > 0:
                old = strip[:, 4 * tx:4 * tx + fade]
                tile[:, :fade] = np.floor(old * (1 - ramp)[None, :, None] + tile[:, :fade] * ramp[None, :, None] + 0.5)
            strip[:, 4 * tx:4 * x1] = tile
        if ty > 0:
            old = out[4 * ty:4 * ty + fade]
            strip[:fade] = np.floor(old * (1 - ramp)[:, None, None] + strip[:fade] * ramp[:, None, None] + 0.5)
        out[4 * ty:4 * y1] = strip
    return Image.fromarray(out, "RGB")


def model_input_size(crop_w: int, crop_h: int, base_w: int, base_h: int) -> tuple[int, int]:
    """What the model is given: the crop as it is, or shrunk to the preset's 1x size if larger."""
    return (crop_w, crop_h) if crop_w <= base_w else (base_w, base_h)


def photo_restores(crops, force: bool) -> bool:
    """One decision for the whole photo, so its 2x and 4x crops all look alike: the restoration
    model is used if any of them has fewer pixels than its file needs, or if `force` asks for it.
    `crops` is (crop width, file width, scale) for every crop of this run. Mirror of photoRestores
    in the dashboard."""
    return force or any(scale > 1 and crop_w < out_w for crop_w, out_w, scale in crops)


def render_crop(img: Image.Image, box, base_w: int, base_h: int, scale: int, strength: float,
                model: bool = True) -> Image.Image:
    """The crop at scale times the preset's size. Mirror of renderCrop in the dashboard.

    At 2x and 4x the result is strength x (restoration model) + (1 - strength) x (plain resize).
    `model` is the photo's decision (see photo_restores); strength 0 is always a plain resize.
    """
    out_w, out_h = base_w * scale, base_h * scale
    crop = img.crop(box)
    if scale == 1 or strength <= 0 or not model:
        return crop.resize((out_w, out_h), Image.Resampling.LANCZOS)
    import numpy as np
    alpha = "A" in crop.getbands() or (crop.mode == "P" and "transparency" in crop.info)
    crop = crop.convert("RGBA" if alpha else "RGB")
    plain = crop.resize((out_w, out_h), Image.Resampling.LANCZOS)
    size = model_input_size(crop.width, crop.height, base_w, base_h)
    small = crop.convert("RGB")
    if size != small.size:
        small = small.resize(size, Image.Resampling.LANCZOS)
    restored = restore_4x(small).resize((out_w, out_h), Image.Resampling.LANCZOS)
    a, b = np.asarray(restored), np.asarray(plain.convert("RGB"))
    mixed = np.empty_like(a)
    for y in range(0, out_h, 256):                       # in bands: a 4x hero is 24 megapixels
        band = strength * a[y:y + 256].astype(np.float32) + (1 - strength) * b[y:y + 256].astype(np.float32)
        mixed[y:y + 256] = np.clip(np.floor(band + 0.5), 0, 255)
    result = Image.fromarray(mixed, "RGB")
    if alpha:
        result.putalpha(plain.getchannel("A"))
    return result


def parse_scales(args, presets: dict, ap) -> dict:
    """{preset name: 1 | 2 | 4} from --scale, --upscale and --preset-scale."""
    if args.upscale and args.scale not in (None, 2):
        ap.error("--upscale means --scale 2; it cannot be combined with another --scale")
    scales = dict.fromkeys(presets, args.scale or (2 if args.upscale else 1))
    for item in ",".join(args.preset_scale or []).split(","):
        if not item.strip():
            continue
        name, _, value = item.partition("=")
        name = name.strip()
        if name not in presets:
            ap.error(f"--preset-scale: unknown preset '{name}'. Presets: {', '.join(presets)}")
        if value.strip() not in ("1", "2", "4"):
            ap.error(f"--preset-scale: '{item.strip()}' must be NAME=1, NAME=2 or NAME=4")
        scales[name] = int(value)
    return scales


def write_json(path: Path, data: dict) -> None:
    path.write_text(json.dumps(data, indent=2, ensure_ascii=False) + "\n")


def read_manifest(folder: Path) -> dict | None:
    path = folder / MANIFEST
    if not path.exists():
        return None
    try:
        return json.loads(path.read_text())
    except json.JSONDecodeError as e:
        sys.exit(f"error: {path} is not valid JSON ({e}). Fix or delete it, then re-run.")


def alt_status(v: dict) -> str:
    if (v.get("alt_text") or "").strip():
        return "current"
    return "stale" if v.get("previous_alt_text") else "pending"


def write_readme(folder: Path, m: dict) -> None:
    cell = lambda s: str(s).replace("|", "\\|").replace("\n", " ")
    w, h = m["source_size"]
    lines = [
        f"# {m['slug']}", "",
        f"- Source file: `{m['source_file']}` ({w}x{h}), kept untouched as `{m['original']}`",
        f"- Head: {m['head_source']}"
        + (f" ({m['faces_found']} faces found)" if m.get("faces_found", 0) > 1 else ""),
        f"- Presets version: {m.get('presets_version')}", "",
        "| Component | Size | File | Alt text | Status | Warnings |",
        "|---|---|---|---|---|---|",
    ]
    for name, v in m["variations"].items():
        lines.append(
            f"| {cell(v.get('label', name))} (`{name}`) | {v['width']}x{v['height']} "
            f"| `{v['file']}` | {cell(v.get('alt_text') or '')} | {v['alt_status']} "
            f"| {cell('; '.join(v.get('warnings', [])) or 'none')} |")
    lines += ["", "Generated by `crop_presets.py`. Edit alt text in `alt-text.json`, "
              "then run `./crop_presets.py --sync`.", ""]
    (folder / "README.md").write_text("\n".join(lines))


def write_index(out: Path) -> None:
    images = {}
    for path in sorted(out.glob(f"*/{MANIFEST}")):
        try:
            m = json.loads(path.read_text())
        except json.JSONDecodeError:
            print(f"warning: skipped unreadable {path}", file=sys.stderr)
            continue
        vs = m.get("variations", {})
        images[path.parent.name] = {
            "folder": path.parent.name,
            "source_file": m.get("source_file"),
            "original": m.get("original"),
            "presets_version": m.get("presets_version"),
            "variations": {n: v["file"] for n, v in vs.items()},
            "alt_pending": sorted(n for n, v in vs.items() if v.get("alt_status") != "current"),
        }
    write_json(out / "index.json", {"images": images})


def process(src: Path, args, config: dict, chosen: list[str]) -> tuple[bool, bool]:
    """Crop one image. Returns (ok, had_warnings)."""
    presets = config["presets"]
    # Re-running on output/<slug>/original.<ext> updates that folder in place.
    existing = read_manifest(src.parent) if src.stem == "original" else None
    if existing and existing.get("original") == src.name:
        folder, slug, source_file = src.parent, existing["slug"], existing["source_file"]
    else:
        slug = slugify(src.stem)
        if not slug:
            print(f"{src}: file name has no letters or digits to build a folder name from",
                  file=sys.stderr)
            return False, False
        folder, source_file = args.out / slug, src.name
        existing = read_manifest(folder)
        if existing and existing.get("source_file") != source_file and not args.force:
            print(f"{src}: {folder} already holds '{existing.get('source_file')}'. "
                  f"Rename one of the sources, or pass --force to replace it.", file=sys.stderr)
            return False, False

    try:
        a = analyse(src, args, presets, chosen)
    except (OSError, ValueError) as e:
        print(f"{src}: cannot read ({e})", file=sys.stderr)
        return False, False
    img, head, faces = a["img"], a["head"], a["faces"]

    if a["head_source"] == "group":
        print(f"{src}: framing {head['count']} of {len(faces)} faces as a group.", file=sys.stderr)
    elif (args.group or args.group_auto) and faces:
        print(f"{src}: group mode needs at least two faces; framing one.", file=sys.stderr)
    elif len(faces) > 1 and args.face is None:
        chosen_i = next(f["index"] for f in faces if f["selected"])
        print(f"{src}: {len(faces)} faces found, using the largest (#{chosen_i} from the "
              f"left). Pass --face N to choose another, or --group to frame them together.",
              file=sys.stderr)

    ext = "." + args.format if args.format else src.suffix.lower()
    ext = {".jpeg": ".jpg"}.get(ext, ext)
    if ext not in (".jpg", ".png", ".webp"):
        ext = ".jpg"
    original = "original" + src.suffix.lower()
    old = (existing or {}).get("variations", {})
    fresh = not existing or existing.get("source_file") != source_file

    print(f"{src}  [{img.width}x{img.height}, head: {a['head_source']}]"
          f"{'' if args.dry_run else '  -> ' + str(folder) + '/'}")
    if not args.dry_run:
        folder.mkdir(parents=True, exist_ok=True)
        if src.resolve() != (folder / original).resolve():
            shutil.copyfile(src, folder / original)      # byte-for-byte, never re-encoded

    variations, warned, boxes = {}, False, []
    photo_model = photo_restores(
        [(a["results"][n]["box"][2] - a["results"][n]["box"][0], presets[n]["width"] * args.scales[n], args.scales[n])
         for n in chosen], args.force_upscale)
    for name in chosen:
        p, res = presets[name], a["results"][name]
        box = list(res["box"])
        prev = {} if fresh else old.get(name, {})
        alt, previous = (prev.get("alt_text") or "").strip(), prev.get("previous_alt_text")
        if alt and prev.get("crop_box") != box:          # re-framed: old alt text is stale
            alt, previous = "", alt
        # The file is `scale` times the preset's size. Whether the restoration model is used at
        # 2x and 4x is decided once for the photo (photo_restores), never crop by crop.
        scale = args.scales[name]
        out_w, out_h = p["width"] * scale, p["height"] * scale
        strength = args.detail_strength
        modelled = scale > 1 and photo_model
        restored = modelled and strength > 0
        v = {
            "label": p.get("label", name),
            "file": variation_filename(slug, name, out_w, out_h, alt, ext),
            "width": out_w, "height": out_h,
            "scale": scale,
            **({"detail_strength": strength} if modelled else {}),
            **({"upscaler": UPSCALER} if restored else {}),
            "crop_box": box,
            "framing": {k: p[k] for k in ("eye_y", "target_x", "head_to_frame")},
            "safe_zone": p.get("safe_zone", "none"),
            "achieved": res["achieved"],
            "warnings": res["warnings"],
            "alt_text": alt,
        }
        if previous and not alt:
            v["previous_alt_text"] = previous
        v["alt_status"] = alt_status(v)
        variations[name] = v
        boxes.append((name, res["box"]))

        if not args.dry_run:
            stale_file = prev.get("file")
            if stale_file and stale_file != v["file"]:
                (folder / stale_file).unlink(missing_ok=True)
            save_image(render_crop(img, res["box"], p["width"], p["height"], scale, strength, photo_model),
                       folder / v["file"], args.quality)
        l, t, r, b = res["box"]
        print(f"  {name:<12} {out_w}x{out_h:<5} box=({l},{t})-({r},{b})  "
              f"{v['file']}  [alt: {v['alt_status']}]"
              + (f"  [restored, detail {strength:g}]" if restored else "  [photo's own pixels]" if scale > 1 and not modelled else ""))
        for w in res["warnings"]:
            warned = True
            print(f"    ! {w}")

    if args.dry_run:
        return True, warned

    if fresh:                                            # replaced source: drop its old crops
        for v in old.values():
            if v["file"] not in {x["file"] for x in variations.values()}:
                (folder / v["file"]).unlink(missing_ok=True)
        if existing and existing.get("original") not in (None, original):
            (folder / existing["original"]).unlink(missing_ok=True)
    manifest = {
        "schema": 1,
        "slug": slug,
        "source_file": source_file,
        "original": original,
        "source_size": [img.width, img.height],
        "presets_version": config.get("version"),
        "head": rounded(head),
        "head_source": a["head_source"],
        "faces_found": len(faces),
        "faces": [rounded(f) for f in faces],
        "subject": "" if fresh else existing.get("subject", ""),
        # Presets not rendered this run (e.g. -p hero) keep their earlier records.
        "variations": {**({} if fresh else old), **variations},
    }
    write_json(folder / MANIFEST, manifest)
    write_readme(folder, manifest)

    if args.debug:
        dbg = img.convert("RGB")
        draw = ImageDraw.Draw(dbg)
        lw = max(2, img.width // 400)
        for name, box in boxes:
            draw.rectangle(box, outline="#ffcc00", width=lw)
            draw.text((box[0] + 3 * lw, box[1] + 3 * lw), name, fill="#ffcc00")
        if head and head.get("group"):
            draw.rectangle((head["x0"], head["top"], head["x1"], head["chin"]),
                           outline="#00e5ff", width=max(1, lw // 2))
            draw.line((head["x0"], head["eye"], head["x1"], head["eye"]), fill="#ff3366", width=lw)
        for f in faces:
            hw = HEAD_ASPECT * (f["chin"] - f["top"]) / 2
            colour = "#00e5ff" if f["selected"] else "#8a8a8a"
            draw.rectangle((f["cx"] - hw, f["top"], f["cx"] + hw, f["chin"]),
                           outline=colour, width=lw)
            draw.line((f["cx"] - hw, f["eye"], f["cx"] + hw, f["eye"]), fill="#ff3366", width=lw)
            draw.text((f["cx"] - hw + 2 * lw, f["top"] + 2 * lw), str(f["index"]), fill=colour)
        dbg.save(folder / "debug.jpg", quality=85)
    return True, warned


def sync(out: Path) -> int:
    """Rename variation files to match alt_text, refresh READMEs and the index."""
    folders = sorted(p.parent for p in out.glob(f"*/{MANIFEST}"))
    if not folders:
        print(f"nothing to sync: no {MANIFEST} under {out}/", file=sys.stderr)
        return 1
    failed = False
    for folder in folders:
        m = read_manifest(folder)
        for name, v in m.get("variations", {}).items():
            v["alt_text"] = (v.get("alt_text") or "").strip()
            if v["alt_text"]:
                v.pop("previous_alt_text", None)
            v["alt_status"] = alt_status(v)
            old = v["file"]
            new = variation_filename(m["slug"], name, v["width"], v["height"],
                                     v["alt_text"], Path(old).suffix)
            if (folder / old).exists():                  # each entry carries its own size, whatever its scale
                with Image.open(folder / old) as im:
                    if im.size != (v["width"], v["height"]):
                        print(f"error: {folder / old} is {im.width}x{im.height}, but {MANIFEST} "
                              f"records {v['width']}x{v['height']}; re-run the crop", file=sys.stderr)
                        failed = True
                        continue
            if v.get("scale", 1) not in SCALES:
                print(f"error: {folder.name}: {name} has scale {v['scale']!r}; expected 1, 2 or 4",
                      file=sys.stderr)
                failed = True
                continue
            if new == old:
                if not (folder / old).exists():
                    print(f"warning: {folder / old} is missing; re-run the crop",
                          file=sys.stderr)
                continue
            if (folder / new).exists():
                print(f"error: cannot rename to {folder / new}: it already exists",
                      file=sys.stderr)
                failed = True
                continue
            if (folder / old).exists():
                (folder / old).rename(folder / new)
                print(f"{folder.name}: {old} -> {new}")
            else:
                print(f"warning: {folder / old} is missing; recorded new name {new}",
                      file=sys.stderr)
            v["file"] = new
        write_json(folder / MANIFEST, m)
        write_readme(folder, m)
    write_index(out)
    print(f"synced {len(folders)} folder(s); index at {out / 'index.json'}")
    return 1 if failed else 0


def main() -> int:
    ap = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("images", nargs="*", type=Path, help="source images")
    ap.add_argument("-p", "--preset", action="append", metavar="NAME",
                    help="preset to render (repeatable; default: every enabled preset)")
    ap.add_argument("-o", "--out", type=Path, default=Path("output"),
                    help="output root (default: ./output)")
    ap.add_argument("-c", "--config", type=Path, default=HERE / "presets.json",
                    help="presets file (default: presets.json beside this script)")
    ap.add_argument("--head", metavar="CX,TOP,CHIN[,EYE_Y]", action="append",
                    help="skip detection: head position in source pixels (the dashboard's "
                         "'Copy CLI command' produces this). Repeat with --group for several.")
    ap.add_argument("--face", type=int, metavar="N",
                    help="with several faces, use the Nth from the left (default: largest)")
    ap.add_argument("--group", action="store_true",
                    help="frame all faces together: their union, padded 20%% each side, "
                         "centred on target_x with the median eye line on eye_y")
    ap.add_argument("--group-auto", action="store_true",
                    help="like --group, but ignore faces under 60%% of the tallest "
                         "(background people); falls back to one face if only one is left")
    ap.add_argument("--model", type=Path, default=DEFAULT_MODEL,
                    help="YuNet ONNX model (default: models/yunet_n_640_640.onnx)")
    ap.add_argument("--format", choices=("jpg", "png", "webp"),
                    help="output format (default: same as source)")
    ap.add_argument("--quality", type=int, default=88, help="JPEG/WebP quality (default 88)")
    ap.add_argument("--scale", type=int, choices=SCALES, metavar="{1,2,4}",
                    help="write every crop at 1, 2 or 4 times the preset's size (default 1). At 2 and 4 "
                         "the restoration model runs on all of them if any has fewer pixels than that")
    ap.add_argument("--upscale", action="store_true", help="same as --scale 2")
    ap.add_argument("--preset-scale", action="append", metavar="NAME=N[,NAME=N...]",
                    help="scale for single presets, overriding --scale: e.g. hero=4,card=2")
    ap.add_argument("--detail-strength", type=float, default=DEFAULT_DETAIL, metavar="0.0-1.0",
                    help="at 2x and 4x, how much of the result comes from the restoration model: "
                         f"0 is a plain resize, 1 is the model alone (default {DEFAULT_DETAIL})")
    ap.add_argument("--sync", action="store_true",
                    help="rename files to match alt_text in each alt-text.json, "
                         "rebuild README.md files and index.json")
    ap.add_argument("--dry-run", action="store_true", help="report crops, write nothing")
    ap.add_argument("--strict", action="store_true", help="exit 2 if any crop has a warning")
    ap.add_argument("--force-upscale", action="store_true",
                    help="at 2x and 4x, run the restoration model even when every such crop already has "
                         "enough pixels (for large photos that are blurry or heavily compressed)")
    ap.add_argument("--force", action="store_true",
                    help="replace a folder that holds a different source file")
    ap.add_argument("--debug", action="store_true",
                    help="also save debug.jpg showing faces, eye lines and crop boxes")
    ap.add_argument("--list", action="store_true", help="list presets and exit")
    args = ap.parse_args()

    if args.sync:
        if args.images:
            ap.error("--sync takes no images")
        return sync(args.out)

    config = load_presets(args.config)
    presets = config["presets"]
    args.scales = parse_scales(args, presets, ap)
    if not 0 <= args.detail_strength <= 1:
        ap.error("--detail-strength must be between 0 and 1")
    args.detail_strength = round(args.detail_strength, 2)

    if args.list:
        for name, p in presets.items():
            state = "" if p.get("enabled", True) else "  (disabled)"
            print(f"{name:<14} {p['width']}x{p['height']:<6} {p.get('label', '')}{state}")
        return 0

    if args.preset:
        unknown = [n for n in args.preset if n not in presets]
        if unknown:
            ap.error(f"unknown preset(s): {', '.join(unknown)} "
                     f"(available: {', '.join(presets)})")
        chosen = list(dict.fromkeys(args.preset))
    else:
        chosen = [n for n, p in presets.items() if p.get("enabled", True)]
    if not chosen:
        sys.exit("error: no presets enabled")
    grouping = args.group or args.group_auto
    if args.face is not None and (args.head or grouping):
        ap.error("--face cannot be combined with --head, --group or --group-auto")
    if args.head and len(args.head) > 1 and not grouping:
        ap.error("several --head values need --group")

    if not args.images:
        ap.error("no images given")
    if (args.head or args.face is not None) and len(args.images) > 1:
        ap.error("--head and --face apply to a single image")

    failed = warned = False
    for src in args.images:
        ok, w = process(src, args, config, chosen)
        failed |= not ok
        warned |= w
    if not args.dry_run and args.out.is_dir():
        write_index(args.out)

    if failed:
        return 1
    if warned and args.strict:
        return 2
    return 0


if __name__ == "__main__":
    sys.exit(main())
