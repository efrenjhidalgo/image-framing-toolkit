#!/usr/bin/env python3
"""Parity test: the CLI (crop_presets.py) and the browser app (framing-dashboard.html)
must produce the same output folder for the same photo.

Each case runs the photo through the CLI, then through the app in headless Chromium
(served from a local server, exported with "Download .zip"), and compares the two
folders: detected heads, crop boxes, file names, alt-text.json and README.md.

    pip install -r requirements-dev.txt
    playwright install chromium          # once
    python3 tests/test_parity.py         # or: pytest tests/

Fixture: tests/fixtures/astronaut.png (NASA portrait of Eileen Collins, public domain,
as distributed with scikit-image). The two-person photo is built from it at run time.
"""
import functools
import http.server
import io
import json
import re
import subprocess
import sys
import threading
import zipfile
from pathlib import Path

import pytest
from PIL import Image, ImageChops, ImageStat

ROOT = Path(__file__).resolve().parent.parent
CLI = ROOT / "crop_presets.py"
FIXTURE = Path(__file__).resolve().parent / "fixtures" / "astronaut.png"

BOX_TOL = 2            # px: crop boxes, each implementation using its own detector
MATHS_TOL = 1          # px: crop boxes when both are given the same heads
HEAD_TOL = 2           # px: detected head positions
ACHIEVED_TOL = 0.02    # achieved eye_y / target_x / head_to_frame
SCORE_TOL = 0.05

# Alt text chosen to stress slugify(): accents, punctuation, an apostrophe, and more than 60 characters.
ALT_TEXT = {
    "hero": "Astronaut in an orange flight suit, smiling — NASA portrait (1990s) with a model shuttle behind her",
    "featured": "Café déjà-vu: l'astronaute & the U.S. flag!",
}
# The only field one side writes and the other does not: it marks crops encoded by the browser.
DASHBOARD_ONLY_KEYS = {"rendered_by"}

CASES = {
    "single": dict(image="astronaut", group=False),
    "two-people": dict(image="pair", group=False),
    "two-people-group": dict(image="pair", group=True),
    # 2x on every crop through "Set all" / --scale, at the default detail strength.
    "single-2x": dict(image="astronaut", group=False, scale=2),
    # A different size per crop: hero 4x, testimonial 2x, the rest 1x.
    "mixed-scales": dict(image="astronaut", group=False, scale={"hero": 4, "testimonial": 2}),
    # Detail strength at both ends: 0 is a plain resize (no model), 1 is the model alone.
    "detail-0": dict(image="astronaut", group=False, scale={"faculty-headshot": 4}, detail=0.0),
    "detail-100": dict(image="astronaut", group=False, scale={"testimonial": 4}, detail=1.0),
    # Group Mode on the large photo. faculty-headshot's crop already has the pixels for 2x, so it is
    # resized from the photo and the model is skipped.
    "bypass-2x": dict(image="pair", group=True, scale={"faculty-headshot": 2}),
    # One decision per photo: featured-5050 at 4x lacks pixels, so faculty-headshot is restored with it.
    "consistent": dict(image="pair", group=True, scale={"faculty-headshot": 2, "featured-5050": 4}),
    # The bypassed crop with --force-upscale / the card's "Enhance anyway": the model runs.
    "force-2x": dict(image="pair", group=True, scale={"faculty-headshot": 2}, detail=0.5, force=True),
}
DEFAULT_DETAIL = 0.4
# At 2x and 4x both sides run the same model on the same tiles, then resize, mix and encode with
# different code (Pillow against the browser canvas). Mean difference allowed between their crops,
# in levels of 255.
UPSCALED_PIXEL_TOL = 3.0


# ---- inputs -------------------------------------------------------------------
def build_images(tmp):
    """The fixture, plus a wide two-person photo made from it (heads of different sizes)."""
    src = Image.open(FIXTURE).convert("RGB")
    pair = Image.new("RGB", (2600, 1400), (118, 122, 128))
    pair.paste(src, (420, 520))
    pair.paste(src.resize((768, 768), Image.LANCZOS), (1380, 330))
    paths = {"astronaut": tmp / "astronaut.png", "pair": tmp / "pair.png"}
    src.save(paths["astronaut"])
    pair.save(paths["pair"])
    return paths


# ---- the CLI side ---------------------------------------------------------------
def run_cli(*args):
    done = subprocess.run([sys.executable, str(CLI), *map(str, args)], cwd=ROOT, capture_output=True, text=True)
    assert done.returncode == 0, f"crop_presets.py {' '.join(map(str, args))} failed:\n{done.stdout}\n{done.stderr}"
    return done.stdout


def read_folder(folder):
    """{file name: bytes} for one output/<slug>/ folder."""
    return {p.name: p.read_bytes() for p in sorted(folder.iterdir()) if p.is_file()}


def scale_args(scale):
    if isinstance(scale, dict):
        return ["--preset-scale", ",".join(f"{name}={n}" for name, n in scale.items())]
    return ["--scale", scale] if scale != 1 else []


def cli_outputs(image, out, group, scale=1, detail=DEFAULT_DETAIL, force=False):
    run_cli(image, "-o", out, "--format", "jpg", *(["--group"] if group else []), *scale_args(scale),
            *(["--force-upscale"] if force else []),
            *(["--detail-strength", detail] if detail != DEFAULT_DETAIL else []))
    folder = out / image.stem
    first = read_folder(folder)
    manifest = json.loads(first["alt-text.json"])
    for name, text in ALT_TEXT.items():
        manifest["variations"][name]["alt_text"] = text
    (folder / "alt-text.json").write_text(json.dumps(manifest, indent=2) + "\n")
    run_cli("--sync", "-o", out)
    return first, read_folder(folder)


# ---- the browser side -----------------------------------------------------------
class QuietHandler(http.server.SimpleHTTPRequestHandler):
    def log_message(self, *args):
        pass


@pytest.fixture(scope="session")
def server():
    handler = functools.partial(QuietHandler, directory=str(ROOT))
    httpd = http.server.ThreadingHTTPServer(("127.0.0.1", 0), handler)
    threading.Thread(target=httpd.serve_forever, daemon=True).start()
    yield f"http://127.0.0.1:{httpd.server_address[1]}/"
    httpd.shutdown()


@pytest.fixture(scope="session")
def browser():
    try:
        from playwright.sync_api import sync_playwright
    except ImportError:
        pytest.fail("Playwright is not installed. Run: pip install -r requirements-dev.txt && playwright install chromium")
    with sync_playwright() as p:
        b = p.chromium.launch()
        yield b
        b.close()


def export_zip(page):
    """Click "Download .zip" (toolbar or Advanced drawer) and return {file name: bytes}."""
    if not page.is_visible("#zipAll"):
        page.click("#advBtn")
    with page.expect_download(timeout=600_000) as dl:           # the restoration model takes about a second a tile
        page.click("#zipAll")
    with zipfile.ZipFile(dl.value.path()) as z:
        assert z.testzip() is None, "the .zip is corrupt"
        return {name.split("/", 1)[1]: z.read(name) for name in z.namelist()}


def browser_outputs(browser, server, image, group, cli_manifest, scale=1, detail=DEFAULT_DETAIL, force=False):
    page = browser.new_page(accept_downloads=True)
    errors = []
    page.on("pageerror", lambda e: errors.append(str(e)))
    page.goto(server)
    # The first visit registers coi-sw.js and reloads once to turn threads on; wait until that is over.
    for _ in range(40):
        try:
            if page.evaluate("crossOriginIsolated && document.readyState === 'complete'"):
                break
        except Exception:                                        # the reload itself
            pass
        page.wait_for_timeout(250)
    assert page.evaluate("crossOriginIsolated && ort.env.wasm.numThreads >= 1"), "the page did not become cross-origin isolated"
    page.set_input_files("#imgFile", str(image))
    page.wait_for_function("/found|no face|unavailable/.test(document.getElementById('status').textContent)", timeout=120_000)
    status = page.text_content("#status")
    assert "unavailable" not in status, f"browser face detection did not run: {status}"
    page.select_option("#fmt", "jpg")
    if group:
        page.check("#group")
    if isinstance(scale, dict):                                  # each card's own switch
        for name, n in scale.items():
            page.click(f'.card[data-name="{name}"] .scale button[data-scale="{n}"]')
    elif scale != 1:                                             # the toolbar's "Set all"
        page.click(f'#scaleAll button[data-scale="{scale}"]')
    if force:                                                    # the card's one-click "Enhance anyway"
        assert "Enhance anyway" in page.text_content(".card .enh:not([hidden])")
        page.click(".card .enh:not([hidden])")
        assert page.is_checked("#force")
    if detail != DEFAULT_DETAIL:                                 # the toolbar's Natural / Max detail slider
        page.eval_on_selector("#detail", "(el, v) => { el.value = v; el.dispatchEvent(new Event('input')); }", round(detail * 100))
    first = export_zip(page)
    for name, text in ALT_TEXT.items():
        page.fill(f'.card[data-name="{name}"] textarea', text)
    renamed = export_zip(page)

    # Same heads in, same boxes out: give the app the CLI's heads and export again. Crop boxes do
    # not depend on scale, so this runs at 1x and spares a second run of the model.
    page.click('#scaleAll button[data-scale="1"]')
    faces = [{k: f[k] for k in ("cx", "top", "chin", "eye")} for f in cli_manifest["faces"]]
    chosen = next((i for i, f in enumerate(cli_manifest["faces"]) if f.get("selected")), 0)
    page.evaluate("""([heads, chosen]) => { faces = heads; selFace = chosen; facesDirty = true; refreshHead(); render(); }""",
                  [faces, chosen])
    same_heads = export_zip(page)
    page.close()
    assert not errors, f"the page threw: {errors}"
    return first, renamed, same_heads


@pytest.fixture(scope="session")
def results(tmp_path_factory, browser, server):
    tmp = tmp_path_factory.mktemp("parity")
    images = build_images(tmp)
    out = {}
    for case, spec in CASES.items():
        scale, detail = spec.get("scale", 1), spec.get("detail", DEFAULT_DETAIL)
        force = spec.get("force", False)
        cli_first, cli_renamed = cli_outputs(images[spec["image"]], tmp / f"out-{case}", spec["group"], scale, detail, force)
        web = browser_outputs(browser, server, images[spec["image"]], spec["group"], json.loads(cli_first["alt-text.json"]), scale, detail, force)
        out[case] = dict(scale=scale, detail=detail, force=force, name=case,
                         cli=cli_first, cli_renamed=cli_renamed, web=web[0], web_renamed=web[1], web_same_heads=web[2],
                         source=images[spec["image"]].read_bytes())
    return out


@pytest.fixture(params=list(CASES))
def case(request, results):
    return results[request.param]


def manifest(folder):
    return json.loads(folder["alt-text.json"])


def crops(folder):
    return {name: v["crop_box"] for name, v in manifest(folder)["variations"].items()}


def shape(value, path=""):
    """The structure of a JSON value: every key path with the type found there."""
    if isinstance(value, dict):
        found = set()
        for k, v in value.items():
            if k not in DASHBOARD_ONLY_KEYS:
                found |= shape(v, f"{path}.{k}")
        return found or {(path, "dict")}
    if isinstance(value, list):
        return {(f"{path}[]", "list")} | (shape(value[0], f"{path}[]") if value and isinstance(value[0], dict) else set())
    return {(path, "number" if isinstance(value, (int, float)) and not isinstance(value, bool) else type(value).__name__)}


def no_numbers(text):
    return re.sub(r"\d+(\.\d+)?", "#", text)


# ---- the assertions ---------------------------------------------------------------
def test_same_faces_detected(case):
    a, b = manifest(case["cli"]), manifest(case["web"])
    assert a["faces_found"] == b["faces_found"], "the two detectors found a different number of faces"
    for fa, fb in zip(a["faces"], b["faces"]):
        for k in ("cx", "top", "chin", "eye"):
            assert abs(fa[k] - fb[k]) <= HEAD_TOL, f"face {fa['index']} {k}: CLI {fa[k]} vs browser {fb[k]}"
        assert fa["selected"] == fb["selected"], f"face {fa['index']}: a different face was chosen"
        assert abs(fa["score"] - fb["score"]) <= SCORE_TOL
    for k in ("cx", "top", "chin", "eye"):
        assert abs(a["head"][k] - b["head"][k]) <= HEAD_TOL, f"head {k}: CLI {a['head'][k]} vs browser {b['head'][k]}"


def test_crop_boxes_within_2px(case):
    a, b = crops(case["cli"]), crops(case["web"])
    assert list(a) == list(b), "the presets cropped differ"
    worst = {name: max(abs(x - y) for x, y in zip(a[name], b[name])) for name in a}
    assert all(d <= BOX_TOL for d in worst.values()), f"crop boxes differ by more than {BOX_TOL}px: {worst}\nCLI {a}\nbrowser {b}"


def test_crop_maths_agree_on_the_same_heads(case):
    a, b = crops(case["cli"]), crops(case["web_same_heads"])
    worst = {name: max(abs(x - y) for x, y in zip(a[name], b[name])) for name in a}
    assert all(d <= MATHS_TOL for d in worst.values()), f"computeCrop and compute_crop disagree: {worst}\nCLI {a}\nbrowser {b}"


@pytest.mark.parametrize("stage", ["", "_renamed"], ids=["pending-alt", "with-alt-text"])
def test_file_names_identical(case, stage):
    a, b = case["cli" + stage], case["web" + stage]
    assert sorted(a) == sorted(b), "the two folders hold different files"
    ma, mb = manifest(a), manifest(b)
    assert {n: v["file"] for n, v in ma["variations"].items()} == {n: v["file"] for n, v in mb["variations"].items()}
    assert ma["original"] == mb["original"] and ma["slug"] == mb["slug"]
    if stage:
        for name in ALT_TEXT:
            assert "pending-alt" not in ma["variations"][name]["file"], "the alt text did not reach the file name"


@pytest.mark.parametrize("stage", ["", "_renamed"], ids=["pending-alt", "with-alt-text"])
def test_manifest_structure_and_values_identical(case, stage):
    a, b = manifest(case["cli" + stage]), manifest(case["web" + stage])
    assert shape(a) == shape(b), f"alt-text.json differs in structure: {sorted(shape(a) ^ shape(b))}"
    for k in ("schema", "slug", "source_file", "original", "source_size", "presets_version", "head_source", "faces_found", "subject"):
        assert a[k] == b[k], f"{k}: CLI {a[k]!r} vs browser {b[k]!r}"
    assert list(a["variations"]) == list(b["variations"])
    for name, va in a["variations"].items():
        vb = b["variations"][name]
        for k in ("label", "file", "width", "height", "framing", "safe_zone", "alt_text", "alt_status", "scale", "detail_strength", "upscaler"):
            assert va.get(k) == vb.get(k), f"{name}.{k}: CLI {va.get(k)!r} vs browser {vb.get(k)!r}"
        for k, x in va["achieved"].items():
            assert abs(x - vb["achieved"][k]) <= ACHIEVED_TOL, f"{name}.achieved.{k}: CLI {x} vs browser {vb['achieved'][k]}"
        assert [no_numbers(w) for w in va["warnings"]] == [no_numbers(w) for w in vb["warnings"]], \
            f"{name}: different warnings\nCLI {va['warnings']}\nbrowser {vb['warnings']}"


@pytest.mark.parametrize("stage", ["", "_renamed"], ids=["pending-alt", "with-alt-text"])
def test_readme_identical_apart_from_measured_numbers(case, stage):
    a = case["cli" + stage]["README.md"].decode().splitlines()
    b = case["web" + stage]["README.md"].decode().splitlines()
    assert len(a) == len(b), "README.md has a different number of lines"
    for la, lb in zip(a, b):
        if la.startswith("| ") and "(`" in la:                    # a table row: only the warnings cell may differ, and only in its numbers
            ca, cb = la.split(" | "), lb.split(" | ")
            assert ca[:-1] == cb[:-1], f"README row differs:\nCLI     {la}\nbrowser {lb}"
            assert no_numbers(ca[-1]) == no_numbers(cb[-1]), f"README warnings differ:\nCLI     {la}\nbrowser {lb}"
        else:
            assert la == lb, f"README line differs:\nCLI     {la}\nbrowser {lb}"


def test_files_are_what_the_manifest_says(case):
    presets = json.loads((ROOT / "presets.json").read_text())["presets"]
    for side in ("cli_renamed", "web_renamed"):
        folder, m = case[side], manifest(case[side])
        assert folder[m["original"]] == case["source"], f"{side}: the original was not copied byte for byte"
        for name, v in m["variations"].items():
            with Image.open(io.BytesIO(folder[v["file"]])) as im:
                assert im.size == (v["width"], v["height"]) and im.format == "JPEG", f"{side}: {v['file']} is {im.format} {im.size}"
                n = scale_of(case, name)
                want = (presets[name]["width"] * n, presets[name]["height"] * n)
                assert im.size == want, f"{side}: {name} is {im.size}, expected {want}"
            assert v["scale"] == n, f"{side}: {name} records scale {v['scale']}, expected {n}"
            assert f"__{want[0]}x{want[1]}__" in v["file"], f"{side}: {v['file']} does not carry its real size"


def scale_of(case, name):
    return case["scale"].get(name, 1) if isinstance(case["scale"], dict) else case["scale"]


def test_model_use_is_one_decision_per_photo(case):
    """At 2x and 4x the model is used on all such crops if any of them has fewer pixels than its
    file needs, or when forced; otherwise on none. Detail strength 0 never uses the model."""
    for side in ("cli", "web"):
        crops = manifest(case[side])["variations"]
        short = lambda v: v["crop_box"][2] - v["crop_box"][0] < v["width"]
        photo = case["force"] or any(scale_of(case, n) > 1 and short(v) for n, v in crops.items())
        for name, v in crops.items():
            modelled = scale_of(case, name) > 1 and photo
            assert ("detail_strength" in v) == modelled, f"{side}: {name} records {v.get('detail_strength')}"
            if modelled:
                assert v["detail_strength"] == case["detail"], f"{side}: {name} records detail {v['detail_strength']}"
            assert (v.get("upscaler") == "realesr-general-x4v3") == (modelled and case["detail"] > 0), f"{side}: {name} upscaler is {v.get('upscaler')}"
    if case["name"] in ("bypass-2x", "consistent", "force-2x"):
        v = manifest(case["cli"])["variations"]["faculty-headshot"]
        assert v["crop_box"][2] - v["crop_box"][0] >= 800, "expected a crop with enough pixels for 2x"
        assert ("upscaler" in v) == (case["name"] != "bypass-2x")


def test_detail_strength_changes_the_picture(results):
    """0 must be the plain resize, 1 the model alone, and they must not be the same image."""
    plain, full = results["detail-0"]["cli"], results["detail-100"]["cli"]
    assert "upscaler" not in manifest(plain)["variations"]["faculty-headshot"]
    with Image.open(io.BytesIO(full[manifest(full)["variations"]["testimonial"]["file"]])) as model_only, \
            Image.open(io.BytesIO(results["mixed-scales"]["cli"][manifest(results["mixed-scales"]["cli"])["variations"]["testimonial"]["file"]])) as blended:
        diff = ImageChops.difference(model_only.convert("RGB").resize((480, 720)), blended.convert("RGB").resize((480, 720)))
        assert sum(ImageStat.Stat(diff).mean) / 3 > 0.3, "detail 1.0 and 0.7 gave the same testimonial crop"


def test_upscaled_crops_look_the_same(case):
    if case["scale"] == 1:
        pytest.skip("not an upscaled case")
    a, b = case["cli"], case["web"]
    compared = 0
    for name, v in manifest(a)["variations"].items():
        other = manifest(b)["variations"][name]
        # The two tools may place a box 1px apart (checked elsewhere). Those are two different
        # crops, so their pixels say nothing about rendering; compare only identical boxes.
        if scale_of(case, name) == 1 or v["crop_box"] != other["crop_box"]:
            continue
        with Image.open(io.BytesIO(a[v["file"]])) as x, Image.open(io.BytesIO(b[other["file"]])) as y:
            diff = ImageChops.difference(x.convert("RGB"), y.convert("RGB"))
            mean = sum(ImageStat.Stat(diff).mean) / 3
        assert mean <= UPSCALED_PIXEL_TOL, f"{name}: CLI and browser crops differ by {mean:.2f} levels on average"
        compared += 1
    assert compared, "no scaled crop had the same box in both tools, so nothing was compared"


if __name__ == "__main__":
    sys.exit(pytest.main([__file__, "-v", *sys.argv[1:]]))
