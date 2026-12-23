# Image-framing toolkit

Crops portraits to fixed component sizes so that eyes, head position and head
size are consistent across a site.

## Files

| File | Role |
|---|---|
| `presets.json` | Shared config: one entry per component. Read by the CLI and the dashboard. |
| `crop_presets.py` | CLI. Finds the head, crops every enabled preset, writes `output/<slug>/`. |
| `framing-dashboard.html` | The browser app: open a photo, detect faces, preview and adjust crops, write alt text, save a folder or a .zip. Also reviews CLI output. No build step. |
| `face-detect.js` | Browser face detection (`window.YuNet.detect`). Runs the same model as the CLI through ONNX Runtime Web. |
| `vendor/ort/` | ONNX Runtime Web 1.31.1, WebAssembly build, unmodified (MIT). About 15 MB. |
| `upscale.js` | The 4x restoration model in the browser (`window.Upscaler.restore`). Mirror of `restore_4x` in the CLI. |
| `vendor/realesrgan/` | `realesr-general-x4v3.onnx` (4.9 MB, BSD-3-Clause, from Real-ESRGAN), its licence, source note and `convert.py`, which rebuilds it from the original PyTorch weights. |
| `coi-sw.js` | Service worker that adds the two headers browsers require before WebAssembly may use threads. Registered by the dashboard; caches nothing. |
| `index.html` | Redirect to the dashboard, so the GitHub Pages root URL works. `.nojekyll` makes Pages serve files as they are. |
| `models/yunet_n_640_640.onnx` | YuNet face detector weights, from the YuNet authors' repo (ShiqiYu/libfacedetection.train). Required for detection. |
| `requirements.txt` | Locked dependency ranges. |
| `tests/test_parity.py` | Parity test: runs the same photos through the CLI and the browser app and compares the output folders. `requirements-dev.txt` holds what it needs. |
| `tests/fixtures/astronaut.png` | Test portrait (NASA, public domain). |
| `.claude/skills/alt-text-sync/SKILL.md` | Skill that writes per-variation alt text and syncs file names and markup. |

## Commands

```bash
pip install -r requirements.txt
./crop_presets.py --list                         # show presets
./crop_presets.py photo.jpg                      # all enabled presets -> output/photo/
./crop_presets.py photo.jpg -p hero -p featured      # selected presets
./crop_presets.py photo.jpg --format webp        # jpg | png | webp
./crop_presets.py photo.jpg --scale 4            # every crop at 1, 2 or 4 times the preset size (--upscale = --scale 2)
./crop_presets.py photo.jpg --preset-scale hero=4,featured=2   # per preset; the rest follow --scale
./crop_presets.py photo.jpg --scale 2 --detail-strength 0.4   # at 2x/4x: share of the restoration model, 0-1 (default 0.4)
./crop_presets.py big.jpg --scale 2 --force-upscale   # run the model even when every scaled crop already has the pixels
./crop_presets.py team.jpg --face 2              # several faces: frame the 2nd from the left (default: largest)
./crop_presets.py team.jpg --group               # frame every detected face together
./crop_presets.py team.jpg --group-auto          # same, ignoring faces under 60% of the tallest
./crop_presets.py team.jpg --group --head 115,235,397,315 --head 520,236,419,327   # manual group
./crop_presets.py photo.jpg --head 812,140,610,372   # manual head: cx,top,chin[,eye_y] in source px
./crop_presets.py --sync                         # after editing alt_text: rename files, rebuild README/index
./crop_presets.py photo.jpg --dry-run            # report boxes and warnings only
./crop_presets.py photo.jpg --debug              # also write debug.jpg with faces and boxes drawn
./crop_presets.py shots/*.jpg --strict           # exit 2 if any crop has a warning
python3 -m http.server 8000                      # then open /framing-dashboard.html
python3 tests/test_parity.py                     # CLI and browser app must agree (needs requirements-dev.txt)
```

## Output layout

```
output/
  index.json                         rebuilt from every <slug>/alt-text.json
  <slug>/
    original.<ext>                   byte-for-byte copy of the source
    alt-text.json                    manifest: head, crop boxes, alt text
    README.md                        generated summary table
    <slug>__<component>__<W>x<H>__<alt-slug>.<ext>
```

- `<slug>` is the source file name, lower-cased, non-alphanumerics to `-`.
  Two sources that produce the same slug collide; the CLI refuses the second
  unless `--force`.
- `<W>x<H>` is the file's real size: the preset's times that crop's scale
  (1, 2 or 4). Crops in one folder can have different scales.
- `<alt-slug>` is the first 60 characters of the slugified alt text, or
  `pending-alt` when there is none.
- **File names follow alt text.** Editing `alt_text` and running `--sync`
  renames the file. Anything that references a variation by name must be
  updated after a sync (the alt-text-sync skill does this). Never rename
  variation files by hand.
- Re-running a crop keeps alt text whose `crop_box` is unchanged. If the box
  changed, the text moves to `previous_alt_text`, `alt_status` becomes `stale`
  and the file goes back to `__pending-alt`.
- `crop_box` is `[left, top, right, bottom]` in upright pixels, i.e. after the
  EXIF orientation is applied. `original.<ext>` keeps its EXIF tag untouched.
- Running the CLI on `output/<slug>/original.<ext>` updates that folder in
  place.

## Several people in one photo

- Default: the largest face is framed. The CLI says how many it found.
- `--face N`: frame the Nth face counted from the left. `--debug` writes
  `debug.jpg` with every face numbered.
- `--group`: one synthetic subject is built from all faces. Its box is the
  union of the head boxes; `target_x` is applied to the centre of that union
  and `eye_y` to the median eye line. `head_to_frame` is applied to the median
  head height, then the frame grows until the union plus 20% of its width on
  each side (`GROUP_PAD`) fits around `target_x`, and every crown and chin fits
  around `eye_y`. So heads come out at the preset's size or smaller, never
  larger. Safe-zone checks use the union box. A `group is cut off by the frame`
  warning means the source is not wide or tall enough.
- `--group-auto`: as `--group`, but faces under 60% of the tallest are dropped
  first (passers-by, people in the background). If one face is left it is
  framed alone.
- `--face` cannot be combined with `--group`, `--group-auto` or `--head`.
  Several `--head` values require `--group`.
- The dashboard's Group Mode toggle does the same with marked heads (each drag
  adds one) or with the faces stored in an opened output folder.

## Preset fields

- `width`, `height`: output size in pixels.
- `eye_y`: where the eye line sits, as a fraction of frame height from the top.
- `target_x`: where the head centre sits, as a fraction of frame width from the left.
- `head_to_frame`: head height, crown to chin, divided by frame height.
- `safe_zone`:
  - `hero-copy`: UI copy block on the side opposite the subject
    (x 0.50-0.95 or 0.05-0.50, y 0.15-0.85). Warns if the head overlaps it.
  - `eyeline-band`: horizontal band of ±0.04 around `eye_y`. Warns if the eyes
    land outside it.
  - `none`.
- `enabled`: `false` skips the preset unless it is named with `-p`.
- `label`: display name.

The six presets are the site's components (version 2.0.0): `hero` 1920x740,
`trio-hero` 640x740, `testimonial` 960x1440, `featured` 370x396,
`faculty-headshot` 400x400, `featured-5050` 1080x1080. The sizes were given by
the site owner. `hero` ("100% x 740") and `trio-hero` ("33% x 740") had no
pixel width; 1920 and 640 assume a 1920px-wide layout. The framing values
(`eye_y`, `target_x`, `head_to_frame`) were chosen here, not specified, and
have not been reviewed against the real components. There is no circular
avatar check any more: the `circle-mask` safe zone was removed on request.

## Rules for changes

- **There are two full implementations: the CLI and the browser app.** Both
  detect, frame, name and write the same folder layout. Everything below is
  duplicated and must be changed in both places in the same edit:
  - framing: `compute_crop` / `check_safe_zone` / `group_head` and the
    constants block (Python) against `computeCrop` / `checkSafeZone` /
    `groupHead` (dashboard). They agree to within 1px.
  - detection: `detect_faces` (Python) against `face-detect.js`, including
    `SCORE_THRESHOLD`, the 0.3 NMS threshold and `CROWN_FROM_EYES`.
  - names: `slugify` / `variation_filename` against `slugify` /
    `variationFilename`.
  - summaries: `write_readme` against `readmeText`.
  - restoration: `restore_4x`, `tile_starts`, `RESTORE_TILE` /
    `RESTORE_OVERLAP` (Python) against `upscale.js` (`restore`, `tileStarts`,
    `TILE` / `OVERLAP`); `render_crop` / `model_input_size` against
    `renderCrop` / `modelInputSize`; `DEFAULT_DETAIL` in both.
- **Scale: 1x, 2x or 4x per crop.** CLI: `--scale N` for all, `--upscale` as an
  alias for `--scale 2`, `--preset-scale NAME=N,...` to override single
  presets, `--detail-strength 0-1`. Dashboard: a 1x | 2x | 4x switch on every
  card (`scales`, default 1x, reset when a new photo is opened), "Set all" and
  the Natural / Max detail slider in the toolbar.
  - The file is the preset size times the scale. The manifest records that
    real size in `width` / `height` and `scale` on every entry;
    `detail_strength` on 2x / 4x crops when the photo is restored, and `upscaler`
    (`"realesr-general-x4v3"`) when it ran. Entries without `scale` are 1x.
  - 1x is the plain crop, as before. **Whether the model is used at 2x and 4x
    is one decision per photo** (`photo_restores` / `photoRestores`), never
    crop by crop, so the scaled crops of one photo always look alike. It is
    used on all of them if any has fewer pixels than its file needs (crop
    width < target width), or when forced. If every scaled crop has the
    pixels, all are resized straight from the photo: real detail kept,
    instant, no `detail_strength` in the entry. Forcing is `--force-upscale`
    in the CLI; in the dashboard it is one switch with two handles, the badge
    on each such card ("photo's own pixels · Enhance anyway", which becomes
    "enhancing · use photo's own pixels") and "Force restore on sharp/large
    photos" in Advanced. Detail strength 0 is always a plain resize.
    History: first the model ran on everything (sharp photos got worse), then
    per crop (two crops of one photo could differ visibly). Do not go back to
    a per-crop rule.
  - The decision covers the crops of one run. The dashboard looks at every
    enabled preset; a CLI run limited with `-p` looks only at those presets,
    so it can decide differently from an earlier full run of the same photo.
  - There is no sharpness measurement. A Laplacian-variance threshold was
    considered and left out: it depends on resolution and subject, there were
    no labelled photos to set it with, and a photo near the threshold could
    be judged differently by the two implementations.
  - `DEFAULT_DETAIL` is 0.4 (was 0.7): faces stay closer to the photo.
  - Pipeline: (a) plain = the crop resized to the target; (b) the model's
    input = the crop as it is, or shrunk to the preset's 1x size when it is
    larger, which bounds the work at the preset's own pixel count; (c) the
    model makes it 4x; (d) that is resized to the target, so at 2x it is
    usually a downscale; (e) result = strength x model + (1 - strength) x
    plain. Alpha comes from the plain resize. Resizes are Lanczos in Pillow
    and canvas scaling in the browser; the mix is numpy in one and a
    `globalAlpha` draw in the other. Files agree to under 1 level on average.
  - Tiles are 128px, stepping 112, the last one on each axis pulled back to
    end at the edge. Each new tile is faded in over its 16px overlap (64px at
    4x): along a row of tiles first, then row into image, which makes the
    blend exact in both directions. The model's reach is 34px, more than the
    overlap, so tiled output is not identical to untiled (mean difference
    about 0.1 level) but no boundary shows: the extra step at a tile edge is
    under 0.05 level. 128px tiles are also the fastest size in WebAssembly.
  - Browser memory: `upscale.js` disposes each tile's tensors and holds one
    row of tiles in floats; `renderCrop` empties each canvas when done with it
    and mixes on the canvas, never through `getImageData` at the target size.
    Finished model crops are kept in `restoredCrops` (cleared with the photo),
    so exporting the same thing again is instant. Keep all three.
  - Export order in the browser (`exportAll`): plan every crop, render all
    changed crops into memory, and only then write. Cancel (the button beside
    a card's progress bar, `exportAbort`) and encoding failures therefore
    leave no files behind; the model stops between tiles with an error named
    `ExportCancelled`, and a folder created for a first save is removed.
    Do not move writes ahead of the render loop.
  - Threads: the dashboard registers `coi-sw.js` and reloads once on the
    first visit so the page is cross-origin isolated; `face-detect.js` and
    `upscale.js` then set `ort.env.wasm.numThreads` to up to 4 (the same
    expression in both, since the first session to load fixes it). Where
    service workers are unavailable everything runs single-threaded as
    before. Threads did not change detection or model output in the parity
    test. Playwright's `page.route` does not see requests that pass through
    the worker; tests that need it block service workers.
  - The crop box does not depend on scale or strength, so alt text is kept
    when only those change. In a saved folder the switches and the slider stay
    live: a change turns the affected badges amber and "Save to folder"
    re-exports just those crops from their stored `crop_box`.
  - `--sync` checks every file against the `width` / `height` its own entry
    records (never the preset's), and that `scale` is 1, 2 or 4.
- **Detection is kept pixel-identical where it can be.** `face-detect.js`
  reimplements `cv2.resize(..., INTER_AREA)` (`areaResize`, including OpenCV's
  use of `1/fx` as the step on both axes) so both detectors see the same
  pixels; the browser then pads to the model's fixed 640x640 input. Do not
  swap that for canvas scaling: it moved heads by about 1px at model scale and
  crop boxes by up to 17px on a 2600px photo. Remaining differences: photos
  over 16 megapixels fall back to canvas scaling in the browser; faces scoring
  near the 0.7 threshold can be found by one and not the other; the CLI also
  retries at 1280px when 640px finds nothing, the browser tries 640px then
  320px only.
- **Run `python3 tests/test_parity.py` after any change to the duplicated
  code.** It fails when crop boxes differ by more than 2px, or when file
  names, `alt-text.json` or `README.md` differ. `rendered_by` is the only
  field allowed on one side only.
- **Draft mode.** A photo opened with "Open photo" becomes a draft: an
  in-memory manifest with a variation record per enabled preset. Nothing is on
  disk until "Save to folder" (Chrome/Edge: pick the output
  root, the app creates `<slug>/` in it) or "Download .zip" (every browser).
  Draft crops are encoded by the browser canvas and marked
  `"rendered_by": "dashboard"`.
- When an output folder is opened, crops are drawn from the stored `crop_box`
  (green badge) until the head or that preset's framing is changed in the
  browser (amber badge: "changed since the last save").
- **"Save to folder"** needs Chrome or Edge and a secure page
  (`https://` or `http://localhost`), because it uses the File System Access
  API. It writes `alt-text.json` and `README.md`, updates `index.json` when
  `output/` itself was opened, renames files whose alt text changed by copying
  their bytes, and re-exports through a canvas only the crops shown with the
  amber badge. Those are marked `"rendered_by": "dashboard"` and are encoded
  by the browser, not Pillow. `readmeText` in the dashboard mirrors
  `write_readme`. Elsewhere (Safari, Firefox) use "Download .zip", which
  contains the whole updated folder. The zip writer is a small stored-only
  implementation in the dashboard; there is no zip library.
- Slider changes made in the dashboard are saved into the crops and the
  manifest but not into `presets.json`. Use "Export presets.json" as well, or
  the next CLI run will crop with the old values and mark the alt text stale.
- `slugify` / `variation_filename` (Python) and `slugify` /
  `variationFilename` (dashboard) must also match, or the dashboard's file-name
  preview lies.
- **Toolbar.** Only Open photo, the format menu, "Set all" (scale), the detail
  slider, one save button and Advanced are in the toolbar. The save button is "Save to folder" where the File
  System Access API exists and "Download .zip" elsewhere; the other one is
  moved into the Advanced drawer at start-up. Open saved folder, presets
  load/export, alt-text.json download and Copy CLI command live in Advanced.
  New secondary controls go there, not in the toolbar.
- The page starts in an empty state (`body.empty`): a dropzone and the
  detector's load indicator. The runtime starts loading on page load.
- The `DEFAULTS` object in the dashboard is a copy of `presets.json`. Update it
  when the defaults change.
- Adding a `safe_zone` value means: the `SAFE_ZONES` list in both files, the
  check in both files, the overlay in `drawPreview`, and the field list above.
- Bump `version` in `presets.json` when a preset's framing or size changes.
- `alt-text.json` is written by the CLI and edited by people, the skill and
  the dashboard. The CLI owns every field except `alt_text` and `subject`.
- `README.md` and `index.json` are generated. Do not edit them.
- The app makes no requests to other hosts. The runtime and model are vendored
  in the repository; do not replace them with CDN links. Photos never leave
  the browser.
- The app must be served over HTTP(S). From `file://` the model cannot be
  fetched, so detection is unavailable and heads have to be marked by hand.

## Hosting

The app is static. GitHub Pages serves it from the root of `main`; the entry
point is `index.html`. Every push to `main` redeploys it.

## Verifying a change

Run `python3 tests/test_parity.py` first. It covers framing, detection,
naming and the summary files for a single portrait and a two-person photo,
with and without Group Mode, plus 2x on every crop, mixed scales, detail
strength 0 and 1, and in Group Mode the high-resolution bypass, the
one-decision-per-photo rule and `--force-upscale`. It takes about six
minutes, nearly all of it the browser running the model. It does not cover EXIF rotation, WebP/PNG
output, reopening a folder, or the folder-save path, so after touching the
maths or the layout also check by hand:

1. Run the CLI on a photo, then again with `--dry-run`; the boxes printed must
   match `crop_box` in the manifest.
2. Serve the folder, use "Open saved folder" (under Advanced) in the dashboard, and confirm
   every card shows the green badge.
3. Write an `alt_text`, run `--sync`, and confirm the file was renamed and
   `index.json` no longer lists it under `alt_pending`.
4. Variation files must come out at exactly the preset's `width` x `height`
   times the crop's `scale`.
5. Open the same photo with "Open photo" in the served app. The detected
   heads and crop boxes must match the CLI's within a pixel or two, and
   "Download .zip" must produce a folder that `--sync` accepts unchanged.

## Known limits

- Detection needs the model file in `models/`. Without it the CLI stops and
  asks for `--model` or `--head`.
- `requirements.txt` pins OpenCV below 5. `cv2.FaceDetectorYN` exists in 5.x
  as well, but this toolkit has only been run on 4.x.
- Group framing only knows about faces. It does not see bodies, so a tall
  standing person next to seated ones is framed by head position alone.
- A wide group rarely fits `testimonial` or `trio-hero` (both portrait);
  expect warnings there.
- The crown is estimated as one eye-to-chin distance above the eyes
  (`CROWN_FROM_EYES`). Tall hair and hats sit above that; use `--head`.
- The crop never extends past the source. When the source is too tight the
  targets are missed and a warning says by how much. `hero` in particular
  needs a wide shot with the subject well off-centre.
- Without the File System Access API the app cannot write to disk; it offers
  a .zip instead.
- Browser crops are resampled and encoded by the canvas, not Pillow. Quality
  and file size differ from the CLI's, and browsers that cannot encode WebP
  (older Safari) fail that export with a message.
- The first detection downloads about 15 MB of WebAssembly.
- The restoration model is generative. It removes blur, noise and JPEG blocks
  and redraws edges, but skin comes out smooth and eyes and teeth are redrawn,
  not recovered: at high detail strength a face can stop looking like the
  person. The default of 0.4 is a compromise, not a guarantee. With
  "Force restore" on a sharp, large photo the result is worse than the plain
  resize, because the model only ever sees the crop at the preset's 1x size.
- It is still slow in the browser. With 4 threads a full set of the five earlier
  presets at 4x from a 1920x1080 photo took 125 seconds in headless Chromium (406 s
  single-threaded; the CLI takes 36 s). Single-threaded it is about one
  second per tile. Cancel stops it between tiles.
- The first visit reloads the page once, about half a second in, to switch
  threads on. If a photo is already open by then the reload is skipped and
  that visit stays single-threaded. The service worker's scope is this site's
  folder; it adds headers to this site's responses and nothing else.
- The bypass compares pixel counts, not sharpness. A large photo that is
  blurry is left alone until someone clicks "Enhance anyway"; nothing detects
  blur.
- The per-photo rule has a cost: one crop that lacks pixels (typically a 4x
  `hero`) sends every other 2x / 4x crop of that photo through the model too,
  including ones that had real detail to keep. Lower the detail strength or
  put those crops at 1x if that matters.
- The ONNX conversion was checked by its output, not number for number against
  PyTorch (see `vendor/realesrgan/README.txt`).
- `--scale 2` / `4` need `onnxruntime` (in `requirements.txt`) when the model
  has to run; the rest of the CLI runs without it.
- A 4x `hero` is 7680x2960 (22.7 megapixels) and a 4x `testimonial` 3840x5760 (22.1); iOS Safari limits a canvas to
  about 16.7 megapixels, so those exports are expected to fail there with a
  message. Not tested on a real device.
- The CLI peaks at about 670 MB for a full 4x set; the browser's JS heap reached 130 MB, since finished crops are held until all are rendered.
