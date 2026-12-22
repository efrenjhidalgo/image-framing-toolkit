# Image-framing toolkit

Crop portraits to a fixed set of component sizes so that eyes, head position
and head size line up across a website.

You give it a photo. It finds the face, then writes one crop per component
(hero banner, grid card, avatar and so on), each framed to the rules in
`presets.json`.

## What is in here

| File | What it does |
|---|---|
| `crop_presets.py` | Command-line tool. Detects the head, crops every preset, writes the results. |
| `framing-dashboard.html` | Browser tool. Preview crops, adjust presets, review results, write alt text. |
| `presets.json` | The component sizes and framing rules. Shared by both tools. |
| `models/yunet_n_640_640.onnx` | Face detector weights (YuNet). Required for detection. |
| `.claude/skills/alt-text-sync/` | Instructions for Claude Code to write alt text for each crop. |
| `README.md` | This file. |
| `CLAUDE.md` | Maintenance notes: design rules, known limits, how to verify a change. |

## Install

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
    photo__hero__1920x800__pending-alt.jpg
    photo__tri-hero__800x1000__pending-alt.jpg
    photo__testimonial__600x600__pending-alt.jpg
    photo__featured__1200x800__pending-alt.jpg
    photo__card__800x600__pending-alt.jpg
    alt-text.json                                 crop boxes and alt text
    README.md                                     summary table
```

The tool prints a warning for every crop that could not meet its framing
targets, and says why.

### Useful options

```bash
./crop_presets.py photo.jpg -p hero -p card      # only these presets
./crop_presets.py photo.jpg --format webp        # jpg, png or webp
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
photo__card__800x600__maria-okafor-head-of-design-at-her-desk.jpg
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

## The dashboard

```bash
python3 -m http.server 8000
```

Then open <http://localhost:8000/framing-dashboard.html>.

- **Open image** to try a photo: drag from the crown of the head to the chin,
  click on the eyes, and see every preset update.
- **Open output folder** to review what the command-line tool produced. Crops
  with a green badge are exactly what the tool wrote.
- **Group Mode** frames several marked heads together.
- Adjust a preset's sliders, then **Export presets.json** to keep the change.
- Type alt text under any crop.

In Chrome or Edge, **Save & Sync Directly to Folder** writes alt text and
renames files in place. In Safari and Firefox, use **Download alt-text.json**,
move the file into `output/<photo>/`, and run `./crop_presets.py --sync`.

## Presets

Each entry in `presets.json` describes one component:

| Field | Meaning |
|---|---|
| `width`, `height` | Output size in pixels. |
| `eye_y` | Where the eye line sits, as a fraction of the height from the top. |
| `target_x` | Where the head centre sits, as a fraction of the width from the left. |
| `head_to_frame` | Head height, crown to chin, divided by frame height. |
| `safe_zone` | Extra check: `hero-copy` (keep the head out of the text area), `eyeline-band` (eyes within a shared band), `circle-mask` (head inside a circular avatar), or `none`. |
| `enabled` | Set to `false` to skip the preset by default. |

## Limits

- Face detection finds faces, not bodies, and misses small or turned-away
  faces in crowded rooms. Check `--debug` output on group shots.
- The top of the head is estimated from the eyes and chin. Hats and tall hair
  sit above the estimate; use `--head` to set it by hand.
- The crop never extends beyond the photo. When there is not enough room, the
  targets are missed and a warning says by how much.
- There is no automated test suite.
- `output/` is ignored by git, so generated crops and source photos are not
  committed.

## Licence

The toolkit's own code is released under the MIT License; see `LICENSE`.

`models/yunet_n_640_640.onnx` is not covered by that licence. It comes from
[ShiqiYu/libfacedetection.train](https://github.com/ShiqiYu/libfacedetection.train)
and is distributed under the BSD 3-Clause License; see
`models/LICENSE-yunet.txt`.

## Credits

Face detection uses YuNet, by Shiqi Yu and contributors, through OpenCV.
