# Image-framing toolkit

Crop portraits to a fixed set of component sizes so that eyes, head position
and head size line up across a website.

**Use it now: <https://efrenjhidalgo.github.io/image-framing-toolkit/>**

You give it a photo. It finds the face, then writes one crop per component
(hero banner, headshot, testimonial and so on), each framed to the rules in
`presets.json`.

There are two ways to use it:

- **In the browser.** Open the app, drop in a photo, adjust, save. Nothing to
  install, and the photo never leaves your computer.
- **From the command line.** For batches and scripts.

Both produce the same folder of files.

## Use it in the browser

Open <https://efrenjhidalgo.github.io/image-framing-toolkit/>, then:

1. **Open photo**, or drop a photo on the page. Faces are found automatically.
2. Check the six previews. Each lists any framing target it could not meet.
3. Fix the framing if needed: drag from the crown of the head to the chin to
   re-mark it, click on the eyes to set the eye line, click another person's
   eyes to choose them, or turn on **Group Mode** to frame everyone.
4. Type alt text under each crop. The file name updates as you type.
5. Save:
   - **Chrome or Edge:** *Save to folder*. Pick a folder once;
     the app creates a subfolder for the photo inside it.
   - **Safari or Firefox:** *Download .zip*.

The first photo takes a few seconds longer while the face detector (about
15 MB) loads.

## What is in here

| File | What it does |
|---|---|
| `crop_presets.py` | Command-line tool. Detects the head, crops every preset, writes the results. |
| `framing-dashboard.html` | The browser app. |
| `face-detect.js`, `vendor/ort/` | Face detection in the browser, and the runtime it needs. |
| `upscale.js`, `vendor/realesrgan/` | Restoration at 2x and 4x, and the model it uses. |
| `index.html` | Sends visitors to the app. |
| `coi-sw.js` | Lets the browser use several processor cores (see "Export at 2x or 4x"). |
| `presets.json` | The component sizes and framing rules. Shared by both tools. |
| `models/yunet_n_640_640.onnx` | Face detector weights (YuNet). Required for detection. |
| `.claude/skills/alt-text-sync/` | Instructions for Claude Code to write alt text for each crop. |
| `README.md` | This file. |
| `CLAUDE.md` | Maintenance notes: design rules, known limits, how to verify a change. |

## Install the command-line tool

Python 3.10 or newer.

```bash
git clone https://github.com/efrenjhidalgo/image-framing-toolkit
cd image-framing-toolkit
pip install -r requirements.txt
```

## Crop a photo

```bash
./crop_presets.py photo.jpg
```

This creates:

```
output/
  index.json
  photo/
    original.jpg                                  untouched copy of your photo
    photo__hero__1920x740__pending-alt.jpg
    photo__trio-hero__640x740__pending-alt.jpg
    photo__testimonial__960x1440__pending-alt.jpg
    photo__featured__370x396__pending-alt.jpg
    photo__faculty-headshot__400x400__pending-alt.jpg
    photo__featured-5050__1080x1080__pending-alt.jpg

    alt-text.json                                 crop boxes and alt text
    README.md                                     summary table
```

The tool prints a warning for every crop that could not meet its framing
targets, and says why.

### Useful options

```bash
./crop_presets.py photo.jpg -p hero -p featured      # only these presets
./crop_presets.py photo.jpg --format webp        # jpg, png or webp
./crop_presets.py photo.jpg --scale 2            # every crop at 2x or 4x the size (see below)
./crop_presets.py photo.jpg --preset-scale hero=4,featured=2   # a size per preset
./crop_presets.py photo.jpg --dry-run            # show the boxes, write nothing
./crop_presets.py photo.jpg --debug              # also save debug.jpg with faces and boxes drawn
./crop_presets.py team.jpg --face 2              # several faces: use the 2nd from the left
./crop_presets.py team.jpg --group               # frame everyone together
./crop_presets.py photo.jpg --head 812,140,610,372   # set the head by hand: cx,top,chin[,eye_y]
./crop_presets.py --list                         # show the presets
./crop_presets.py --help
```

## What makes a photo work

The presets are demanding. A photo crops cleanly when:

- there is **one intended subject**, or you say which with `--face` or `--group`;
- there is **space around the head** on both sides and above. `hero` puts the
  subject a quarter of the way in from the left, so it needs a lot of room to
  the right;
- it is **large enough**. `hero` is 1920 pixels wide; anything narrower is
  upscaled, and the tool says so.

Tight headshots and vertical phone photos will produce warnings on most
presets. That is the tool telling you the photo does not fit, not a bug.

## Alt text and file names

Each crop's file name ends with its alt text, shortened:

```
photo__featured__370x396__maria-okafor-head-of-design-at-her-desk.jpg
```

Until alt text exists the name ends in `pending-alt`. To add it, edit
`alt_text` in `output/<photo>/alt-text.json`, then run:

```bash
./crop_presets.py --sync
```

This renames the files to match. **Changing alt text changes the file name**,
so update anything that links to the old name.

If a later run crops a photo differently, its old alt text is kept as
`previous_alt_text`, marked stale, and the file goes back to `pending-alt`.

## More in the browser app

- **Advanced → Open saved folder** reopens a folder saved earlier, by the app or the
  command-line tool, to change alt text or framing. A green badge means the
  preview is exactly the saved file; amber means you have changed it since.
- Adjust a preset's sliders, then **Advanced → Export presets.json** to keep the change
  for the command-line tool.
- The **Format** menu chooses JPG, WebP or PNG for a new photo.

## Export at 2x or 4x, with restoration

Every crop card has a **1x | 2x | 4x** switch, and the toolbar's **Set all**
changes every card at once. The card shows the size that will be written:
`hero` is 1920x740, 3840x1480 or 7680x2960, and the file name says the same.
Crops in one folder can have different sizes. On the command line:

```bash
./crop_presets.py photo.jpg --scale 2                    # every crop (--upscale means the same)
./crop_presets.py photo.jpg --preset-scale hero=4,featured=2 # a size per preset
./crop_presets.py photo.jpg --scale 4 --detail-strength 0.6
./crop_presets.py big.jpg --scale 2 --force-upscale       # restore even when the photo has the pixels
```

1x is the plain crop. At 2x and 4x a restoration model (Real-ESRGAN's
`realesr-general-x4v3`, 4.9 MB, in `vendor/realesrgan/`) can remove blur,
noise and JPEG blocks and redraw edges and texture.

Whether it is used is decided once per photo, so all the 2x and 4x crops of
a photo look alike:

- If any of them needs more pixels than the photo has, all of them go
  through the model.
- If the photo has enough pixels for all of them, none do. They are resized
  straight from your photo, keep its real detail and export at once. Each
  such card shows **photo's own pixels · Enhance anyway**.

Click that badge when a large photo looks soft or heavily compressed: every
2x and 4x crop of the photo is then restored. Click it again to go back.
(The same switch is "Force restore on sharp/large photos" under Advanced,
and `--force-upscale` on the command line.) The app does not judge
sharpness; it only counts pixels, so that call is yours.

The **Natural ↔ Max detail** slider (`--detail-strength`, default 40%) sets
how much of the result is the model's and how much is a plain resize of your
photo:

- **Natural (0%)** is the plain resize. The model is skipped. Nothing is
  cleaned, and nothing is invented.
- **Max detail (100%)** is the model alone: the cleanest and sharpest result,
  and the one most likely to change a face.

Things to know before relying on it:

- **It redraws; it does not recover.** Skin comes out smooth, and eyes and
  teeth are drawn afresh. Check every face at full size before publishing a
  2x or 4x portrait. Lower the slider if the person stops looking like
  themselves.
- **It takes a while in the browser.** A card shows `tile 12 of 80` and a
  **Cancel** button while it works. Cancel stops after the current tile and
  writes nothing; crops that had finished are kept, so exporting again picks
  up from there. With four processor cores, all five crops (of the earlier, similar-sized presets) of a 1920x1080
  photo at 4x took about two minutes (the command line: 36 seconds), and
  five crops of a small photo 14 seconds.
- **The page reloads once on your first visit.** That switches on the use of
  several cores (`coi-sw.js`). Where the browser does not allow it, the app
  still works, about three times slower.
- **Forcing it on a sharp photo makes the photo worse.** The model works from
  the crop at the preset's 1x size, so real fine detail beyond that only
  survives through the plain-resize share.
- Changing a size or the slider keeps the crop box and the alt text. In a
  saved folder, change them and save again; only the affected crops are
  exported anew.
- `alt-text.json` records `scale` for every crop, and `detail_strength` and
  `upscaler` for the 2x and 4x ones. `--sync` checks each file against the
  size its entry records.
- Both tools run the same model on the same tiles and give the same pixels
  from it, to within one brightness level. The files still differ slightly,
  because resizing, mixing and encoding are done by Pillow in one and the
  browser in the other.
- Very large images (a 4x `hero` is 22.7 megapixels) may not export on phones.

## Hosting

The app is a static site: any web server that serves this folder will run it.
This repository is published with GitHub Pages at
<https://efrenjhidalgo.github.io/image-framing-toolkit/>, and every push to
`main` updates it. A fork gets its own copy by enabling Pages (Settings,
Pages, deploy from the `main` branch).

To run it on your own computer:

```bash
python3 -m http.server 8000
```

Then open <http://localhost:8000/>. Opening the HTML file directly from disk
does not work for face detection; it has to be served.

## Presets

Each entry in `presets.json` describes one component:

| Field | Meaning |
|---|---|
| `width`, `height` | Output size in pixels. |
| `eye_y` | Where the eye line sits, as a fraction of the height from the top. |
| `target_x` | Where the head centre sits, as a fraction of the width from the left. |
| `head_to_frame` | Head height, crown to chin, divided by frame height. |
| `safe_zone` | Extra check: `hero-copy` (keep the head out of the text area), `eyeline-band` (eyes within a shared band), or `none`. |
| `enabled` | Set to `false` to skip the preset by default. |

## Limits

- Face detection finds faces, not bodies, and misses small or turned-away
  faces in crowded rooms. Check `--debug` output on group shots.
- The browser app and the command-line tool can disagree on faint faces, and
  their image files are encoded differently, so the same photo does not give
  byte-identical crops from both.
- The top of the head is estimated from the eyes and chin. Hats and tall hair
  sit above the estimate; use `--head` to set it by hand.
- The crop never extends beyond the photo. When there is not enough room, the
  targets are missed and a warning says by how much.
- `output/` is ignored by git, so generated crops and source photos are not
  committed.

## Testing

The command-line tool and the browser app are two separate implementations.
The parity test runs the same photos through both and fails if they drift
apart:

```bash
pip install -r requirements-dev.txt
playwright install chromium        # once; downloads a headless browser
python3 tests/test_parity.py       # or: pytest tests/
```

It starts its own local server, opens the app in headless Chromium, and
compares the two output folders for a single portrait (at 1x, at 2x, with a
different size per crop, and at detail strength 0 and 1) and a two-person
photo (framed alone, with Group Mode, with a crop large enough to skip the
model, with a second crop that pulls it back in, and with the model forced
on). It
checks that:

- both find the same faces, within 2px;
- every crop box matches within 2px, and within 1px when both are given the
  same heads;
- file names are identical, before and after alt text is written;
- `alt-text.json` has the same structure and values, and `README.md` matches
  line for line (measured numbers inside warnings may differ in the last
  digit);
- every file is exactly the preset size times its scale, the model ran on
  all 2x and 4x crops of a photo or on none, by the rule above (and not at
  detail strength 0), and the two tools'
  scaled crops differ by less than 3 brightness levels on average.

It takes about six minutes, most of it the browser running the model. It does not test EXIF-rotated photos, WebP or PNG
output, or saving straight to a folder.

## Licence

The toolkit's own code is released under the MIT License; see `LICENSE`.

`models/yunet_n_640_640.onnx` is not covered by that licence. It comes from
[ShiqiYu/libfacedetection.train](https://github.com/ShiqiYu/libfacedetection.train)
and is distributed under the BSD 3-Clause License; see
`models/LICENSE-yunet.txt`.

`tests/fixtures/astronaut.png` is a NASA portrait of astronaut Eileen Collins,
in the public domain.

`vendor/ort/` is ONNX Runtime Web by Microsoft, under the MIT License; see
`vendor/ort/LICENSE`.

`vendor/realesrgan/realesr-general-x4v3.onnx` holds the `realesr-general-x4v3`
weights from [Real-ESRGAN](https://github.com/xinntao/Real-ESRGAN) by Xintao
Wang and others, converted to ONNX without changing them, under the BSD
3-Clause License; see `vendor/realesrgan/LICENSE` and
`vendor/realesrgan/README.txt`.

## Credits

Face detection uses YuNet, by Shiqi Yu and contributors, through OpenCV on the
command line and ONNX Runtime Web in the browser.
