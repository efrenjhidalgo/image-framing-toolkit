---
name: alt-text-sync
description: Write and keep in sync the alt text for every image variation produced by crop_presets.py. Use after cropping images, when an output/<slug>/alt-text.json has pending or stale entries, when asked to write, audit or fix alt text for hero, trio-hero, testimonial, featured, faculty-headshot or featured-5050 images, or when markup references a variation file with missing or stale alt text.
---

# Alt text sync

One source photo becomes several variations, and each shows a different amount
of the scene. A faculty headshot is a face; the hero banner of the same photo
may show a room. Alt text that is right for one is wrong for the other. This
skill writes one alt text per variation, lets the CLI rename the files to
match, and makes the markup agree.

## Layout

```
output/
  index.json                         every processed image; "alt_pending" lists unfinished variations
  <slug>/
    original.<ext>                   untouched source. Never edit, never describe.
    alt-text.json                    manifest. The single source of truth for alt text.
    README.md                        generated summary. Never edit.
    <slug>__<component>__<W>x<H>__<alt-slug>.<ext>
```

`<alt-slug>` is `pending-alt` until alt text exists. The file name is derived
from the alt text, so **the file is renamed whenever its alt text changes**.
Never rename variation files by hand: edit `alt_text` and run
`./crop_presets.py --sync`.

Each entry under `variations` in `alt-text.json`:

| Field | Meaning |
|---|---|
| `file` | Current file name. Maintained by the CLI. |
| `crop_box` | `[left, top, right, bottom]` in upright source pixels. |
| `alt_text` | The alt text. The only field this skill writes, with `subject`. |
| `alt_status` | `pending` (never written), `stale` (crop box changed since it was written), `current`. Maintained by the CLI. |
| `previous_alt_text` | Present when stale: what was written for the old crop box. |
| `warnings` | Framing problems the CLI found. |

Stale detection is the CLI's job: when a re-run produces a different
`crop_box`, it moves `alt_text` to `previous_alt_text`, blanks `alt_text` and
renames the file back to `…__pending-alt`. Do not second-guess it by comparing
boxes yourself.

The dashboard's "Save to folder" can also write alt text and
rename files. Treat whatever is in `alt-text.json` as current; do not undo
entries marked `"rendered_by": "dashboard"`.

If the output root is not `output/` (`-o` was used), use that directory and
pass the same `-o` to `--sync`.

## Steps

1. **Find the work.** Read `output/index.json` and take every variation listed
   in `alt_pending`, or only the slug the user named. If there is no `output/`,
   run `./crop_presets.py <images>` first or ask where the images are.
2. **Read** each affected `output/<slug>/alt-text.json`. Entries with
   `alt_status: "current"` are finished: leave them alone, including ones a
   person has reworded.
3. **Look at each variation that needs text.** Open the variation file itself
   with the Read tool, not `original.<ext>`. Describe only what is inside the
   crop. For a stale entry, start from `previous_alt_text` and correct whatever
   the new crop no longer shows or now shows.
4. **Establish the subject once per image.** If the person's name or role is
   not in `subject`, in nearby markup, or in the source file name, ask the
   user, then store it in `subject`. Never guess a name, and never infer
   identity, age, ethnicity, health or mood beyond what is plainly visible.
   When `faces_found` is above 1 and `head_source` is not `group`, confirm
   which person the crops are of. When `head_source` is `group`, the crops are
   of everyone: describe the group, and name people only if the user supplies
   the names in left-to-right order.
5. **Write** `alt_text` (rules below) into `alt-text.json`. Change nothing
   else in the file.
6. **Run `./crop_presets.py --sync`.** It renames each file to match its alt
   text, updates `file` and `alt_status`, and rebuilds every `README.md` and
   `index.json`. It prints one `old -> new` line per rename. Keep that list.
7. **Sync the markup.** For every rename, search the project (excluding
   `output/`) for the old file name and replace it with the new one. Then for
   every variation, find references to its file (`<img>`, `<Image>`,
   `<source>`, Markdown images, frontmatter, JSON content) and set `alt` to
   match `alt_text`. Where an image is decorative on purpose (`alt=""` with
   `role="presentation"` or `aria-hidden`), leave the `alt` and mention it.
8. **Report**: entries written, entries rewritten because they were stale,
   files renamed, markup files edited, and any variation whose `warnings`
   mention a clipped head or a centre-crop fallback. Those crops should usually
   be redone before their alt text is trusted.

## Writing rules

- One sentence saying what the crop shows and why it is on the page. Aim for
  under 125 characters. No "image of" or "photo of". End with a full stop.
- The first 60 characters become the file name, so put the identifying words
  first: "Maria Okafor, head of design, at her desk.", not "A smiling woman
  who is Maria Okafor…".
- Two variations of the same component and size must not start with the same
  60 characters, or `--sync` will refuse the second rename.
- Scale the detail to the component:

  | Component | What to describe |
  |---|---|
  | `faculty-headshot` | Name and role only. The face is all that is visible. |
  | `featured` | Person plus one detail of setting or action. The image is small. |
  | `featured-5050` | Person, action and setting. |
  | `trio-hero` | Person plus posture or what they are doing; the column shows more of the body. |
  | `testimonial` | Person, posture and setting; the tall frame shows most of the body. |
  | `hero` | Person and the wider scene. Do not repeat the headline that sits over the image. |

  For components not listed, judge from `framing.head_to_frame`: the larger
  the head, the less setting there is to describe.
- Variations of the same source must not contradict each other, and should
  not be identical unless they show the same thing.
- Text visible in the crop (a sign, a slide) goes in the alt text only if a
  reader needs it.

## Checks before finishing

- `output/index.json` shows an empty `alt_pending` for every slug worked on.
- Every `file` in the manifests exists on disk, and none ends in
  `__pending-alt`.
- No markup still references an old file name or `__pending-alt`.
