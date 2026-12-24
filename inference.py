"""Final 7-category defect inference for Streamlit (2026-12-25 port).

Same models as the Android app: compact per-category binary RandomForests
(models/<category>.bin.gz + classifier.bin.gz + meta.json, each < 25 MB for
GitHub web upload), loaded lazily per category. No scikit-learn needed at
runtime; the forest format is parsed with numpy only.

Pipeline mirrors Android: guide-frame object segmentation (border flood
fill, shadow rule, closing, central-component union) -> object-only crop
with neutral background -> auto category detection (manual override +
session lock handled by caller) -> 5-variant TTA-averaged defect
probabilities -> PASS / REVIEW / FAIL, or RETAKE when no distinct object
is found (no verdict is invented from background).

HONESTY: benchmark/proxy training data (several non-commercial licences);
PASS is provisional until a karkhana pilot retrains on its own good and
defective parts. Browser camera has no flash/tap-focus control.
"""
from __future__ import annotations

import gzip
import io
import json
import platform
import struct
import threading
from pathlib import Path

import numpy as np
from PIL import Image, ImageEnhance

_BASE = Path(__file__).resolve().parent
_MODEL_DIRS = [_BASE / "models", _BASE, Path.cwd() / "models", Path.cwd()]
GUIDE = (0.10, 0.07, 0.90, 0.93)  # fractions, same as Android
NEUTRAL = 160

_lock = threading.Lock()
_meta = None
_meta_error = None
_forests: dict = {}


def _find(name: str):
    for d in _MODEL_DIRS:
        p = d / name
        if p.is_file():
            return p
    return None


def _load_meta():
    global _meta, _meta_error
    if _meta is not None:
        return _meta
    with _lock:
        if _meta is not None:
            return _meta
        p = _find("meta.json")
        if p is None:
            _meta_error = "meta.json not found in models/"
            return None
        try:
            _meta = json.loads(p.read_text())
        except Exception as exc:
            _meta_error = f"meta.json unreadable: {exc}"
            return None
        return _meta


class Forest:
    """Compact flat-array forest, identical format to Android Model.kt."""

    def __init__(self, path: Path):
        raw = gzip.decompress(path.read_bytes())
        n_trees, n_classes, total, n_leaves = struct.unpack_from(">4i", raw, 0)
        off = 16
        offsets = np.frombuffer(raw, dtype=">i4", count=n_trees + 1, offset=off)
        off += 4 * (n_trees + 1)
        left = np.frombuffer(raw, dtype=">i2", count=total, offset=off)
        off += 2 * total
        right = np.frombuffer(raw, dtype=">i2", count=total, offset=off)
        off += 2 * total
        feature = np.frombuffer(raw, dtype=">i2", count=total, offset=off)
        off += 2 * total
        threshold = np.frombuffer(raw, dtype=">f4", count=total, offset=off)
        off += 4 * total
        leaf_index = np.frombuffer(raw, dtype=">i4", count=total, offset=off)
        off += 4 * total
        leaf_values = np.frombuffer(raw, dtype=np.uint8,
                                    count=n_leaves * n_classes, offset=off)
        self.n_trees, self.n_classes = n_trees, n_classes
        self.offsets = offsets.astype(np.int64)
        self.left, self.right = left.astype(np.int64), right.astype(np.int64)
        self.feature = feature.astype(np.int64)
        self.threshold = threshold.astype(np.float64)
        self.leaf_index = leaf_index.astype(np.int64)
        self.leaf_values = leaf_values.reshape(n_leaves, n_classes).astype(
            np.float64) / 255.0

    def proba(self, feats: np.ndarray) -> np.ndarray:
        feats = np.atleast_2d(np.asarray(feats, dtype=np.float64))
        out = np.zeros((len(feats), self.n_classes))
        for t in range(self.n_trees):
            base = int(self.offsets[t])
            node = np.zeros(len(feats), dtype=np.int64)
            for _ in range(64):
                idx = base + node
                is_leaf = self.left[idx] == -1
                if is_leaf.all():
                    break
                go_left = feats[np.arange(len(feats)),
                                self.feature[idx]] <= self.threshold[idx]
                nxt = np.where(go_left, self.left[idx], self.right[idx])
                node = np.where(is_leaf, node, nxt)
            li = self.leaf_index[base + node]
            valid = li >= 0
            if valid.any():
                out[valid] += self.leaf_values[li[valid]] / self.n_trees
        return out


def _forest(key: str) -> Forest:
    with _lock:
        if key not in _forests:
            p = _find(f"{key}.bin.gz")
            if p is None:
                raise FileNotFoundError(f"model file {key}.bin.gz not found")
            _forests[key] = Forest(p)
        return _forests[key]


def _versions() -> str:
    return f"python {platform.python_version()}, numpy {np.__version__}"


def model_status() -> dict:
    meta = _load_meta()
    if meta is None:
        return {"mode": "unavailable", "is_demo": True, "error": _meta_error,
                "categories": {}, "versions": _versions()}
    cats = meta.get("categories", {})
    missing = [k for k in list(cats) + ["classifier"]
               if _find(f"{k}.bin.gz") is None]
    return {"mode": "rf_categories" if not missing else "unavailable",
            "is_demo": bool(missing),
            "error": (f"missing model files: {missing}" if missing else None),
            "categories": cats,
            "category_classifier": meta.get("category_classifier", {}),
            "loaded_forests": sorted(_forests),
            "versions": _versions()}


def _pad_square(im: Image.Image, shade: int = NEUTRAL) -> Image.Image:
    im = im.convert("RGB")
    w, h = im.size
    if w == h:
        return im
    side = max(w, h)
    out = Image.new("RGB", (side, side), (shade, shade, shade))
    out.paste(im, ((side - w) // 2, (side - h) // 2))
    return out


def features_from_image(im_rgb: Image.Image) -> np.ndarray:
    """402 features, identical to training (src/train_categories.py)."""
    im_rgb = _pad_square(im_rgb)
    im = np.asarray(im_rgb.convert("L").resize((64, 64), Image.BICUBIC),
                    dtype=np.float32) / 255
    gx = np.gradient(im, axis=1)
    gy = np.gradient(im, axis=0)
    mag = np.hypot(gx, gy)
    ang = (np.arctan2(gy, gx) + np.pi) / (2 * np.pi)
    feats = [im.mean(), im.std(), np.percentile(im, 10),
             np.percentile(im, 90), mag.mean(), mag.std()]
    for i in range(4):
        for j in range(4):
            m = mag[i * 16:(i + 1) * 16, j * 16:(j + 1) * 16].ravel()
            a = (ang[i * 16:(i + 1) * 16, j * 16:(j + 1) * 16].ravel()
                 * 8).astype(int) % 8
            h = np.bincount(a, weights=m, minlength=8)
            feats.extend((h / (h.sum() + 1e-6)).tolist())
    feats.extend((np.asarray(
        Image.fromarray((im * 255).astype(np.uint8)).resize(
            (16, 16), Image.BICUBIC), dtype=np.float32).ravel() / 255).tolist())
    rgb = np.asarray(im_rgb.convert("RGB").resize((64, 64), Image.BICUBIC),
                     dtype=np.float32) / 255
    r, g, b = rgb[..., 0], rgb[..., 1], rgb[..., 2]
    mx = rgb.max(axis=2)
    mn = rgb.min(axis=2)
    sat = np.where(mx > 0, (mx - mn) / np.maximum(mx, 1e-6), 0)
    feats += [r.mean(), g.mean(), b.mean(), r.std(), g.std(), b.std(),
              sat.mean(), sat.std(), (r - g).mean(), (g - b).mean(),
              (r - b).mean(), mx.mean()]
    return np.array(feats, dtype=np.float32)


def _centre_crop(im: Image.Image, frac: float) -> Image.Image:
    w, h = im.size
    cw, ch = int(w * frac), int(h * frac)
    x, y = (w - cw) // 2, (h - ch) // 2
    return im.crop((x, y, x + cw, y + ch))


def _tta_images(im: Image.Image):
    out = im.copy()
    out.thumbnail((384, 384))
    yield out
    yield out.transpose(Image.FLIP_LEFT_RIGHT)
    yield _centre_crop(out, 0.94)
    yield ImageEnhance.Brightness(out).enhance(0.93)
    yield ImageEnhance.Brightness(out).enhance(1.07)


def _tta_proba(forest: Forest, im: Image.Image) -> np.ndarray:
    feats = np.stack([features_from_image(v) for v in _tta_images(im)])
    return forest.proba(feats).mean(axis=0)


def _otsu(values: np.ndarray) -> float:
    hist, edges = np.histogram(values, bins=64, range=(0.0, 1.0))
    hist = hist.astype(float)
    centers = (edges[:-1] + edges[1:]) / 2
    w0 = np.cumsum(hist)
    total = hist.sum()
    sum_all = (hist * centers).sum()
    mu0 = np.cumsum(hist * centers) / np.maximum(w0, 1e-9)
    mu1 = (sum_all - np.cumsum(hist * centers)) / np.maximum(total - w0, 1e-9)
    between = w0[:-1] * (total - w0[:-1]) * (mu0[:-1] - mu1[:-1]) ** 2
    return float(centers[:-1][np.argmax(between)]) if between.size else 0.15


def segment(img: Image.Image, manual: bool = False) -> dict:
    """Port of Android ObjectScanner.segmentPixels (numpy/scipy)."""
    from scipy import ndimage

    w, h = img.size
    expand_x = (GUIDE[2] - GUIDE[0]) * 0.10
    expand_y = (GUIDE[3] - GUIDE[1]) * 0.10
    gl = max(0.0, GUIDE[0] - expand_x)
    gt = max(0.0, GUIDE[1] - expand_y)
    gr = min(1.0, GUIDE[2] + expand_x)
    gb = min(1.0, GUIDE[3] + expand_y)
    guide = (int(w * gl), int(h * gt), int(w * gr), int(h * gb))
    crop = img.crop(guide)
    scale = min(1.0, 420.0 / max(crop.size))
    sw = max(8, int(crop.width * scale))
    sh = max(8, int(crop.height * scale))
    small = crop.resize((sw, sh), Image.BICUBIC)
    arr = np.asarray(small, dtype=np.float64) / 255.0
    ring = max(1, min(sw, sh) // 40)
    border_mask = np.zeros((sh, sw), bool)
    border_mask[:ring] = border_mask[-ring:] = True
    border_mask[:, :ring] = border_mask[:, -ring:] = True
    border = arr[border_mask]
    bg = np.median(border, axis=0)
    bg_lum = 0.299 * bg[0] + 0.587 * bg[1] + 0.114 * bg[2]
    bg_chroma = bg / max(1e-6, bg.sum())
    diff = np.sqrt(((arr - bg) ** 2).mean(axis=2))
    lum = 0.299 * arr[..., 0] + 0.587 * arr[..., 1] + 0.114 * arr[..., 2]
    s = np.maximum(1e-6, arr.sum(axis=2))
    chroma_diff = np.sqrt(((arr / s[..., None] - bg_chroma) ** 2).mean(axis=2))
    grad = np.zeros_like(lum)
    grad[:, :-1] = np.maximum(grad[:, :-1], np.abs(lum[:, :-1] - lum[:, 1:]))
    grad[:, 1:] = np.maximum(grad[:, 1:], np.abs(lum[:, 1:] - lum[:, :-1]))
    grad[:-1] = np.maximum(grad[:-1], np.abs(lum[:-1] - lum[1:]))
    grad[1:] = np.maximum(grad[1:], np.abs(lum[1:] - lum[:-1]))
    border_diff = np.sqrt(((border - bg) ** 2).mean(axis=1))
    p90 = float(np.percentile(border_diff, 90))
    o = _otsu(diff)
    thresholds = ([0.018, 0.028] if manual else []) + [
        max(0.045, min(o, 0.22)), max(0.060, p90 * 1.6),
        max(0.085, o * 1.35), 0.14]
    lo = 0.015 if manual else 0.04
    thresholds = sorted({min(0.30, max(lo, t)) for t in thresholds})

    structure8 = np.ones((3, 3), bool)
    cross = np.array([[0, 1, 0], [1, 1, 1], [0, 1, 0]])
    best = None
    best_quality = -1e18
    for thr in thresholds:
        passable = diff <= thr
        if not manual:
            shadow = ((lum < bg_lum - 0.03) & (bg_lum - lum <= 0.38)
                      & (chroma_diff <= 0.045) & (grad <= 0.05))
            passable = passable | shadow
        labels, _ = ndimage.label(passable, structure=cross)
        border_labels = set(np.unique(np.concatenate(
            [labels[0], labels[-1], labels[:, 0], labels[:, -1]]))) - {0}
        background = np.isin(labels, list(border_labels)) if border_labels \
            else np.zeros_like(passable)
        mask = ndimage.binary_fill_holes(
            ndimage.binary_closing(~background, structure=structure8))
        comp_labels, ncomp = ndimage.label(mask, structure=structure8)
        if ncomp == 0:
            continue
        sizes = ndimage.sum(mask, comp_labels, range(1, ncomp + 1))
        min_size = max(10, int(sw * sh * 0.0008))
        keep_ids = [i + 1 for i, sz in enumerate(sizes) if sz >= min_size]
        if not keep_ids:
            continue
        largest_id = max(keep_ids, key=lambda i: sizes[i - 1])
        slices = ndimage.find_objects(comp_labels)
        ls = slices[largest_id - 1]
        ex = (ls[1].stop - ls[1].start) * 0.30
        ey = (ls[0].stop - ls[0].start) * 0.30
        kept = []
        for cid in keep_ids:
            cs = slices[cid - 1]
            cx = (cs[1].start + cs[1].stop - 1) / 2
            cy = (cs[0].start + cs[0].stop - 1) / 2
            if (cid == largest_id
                    or sizes[cid - 1] >= 0.25 * sizes[largest_id - 1]
                    or (sizes[cid - 1] >= 0.05 * sizes[largest_id - 1]
                        and ls[1].start - ex <= cx <= ls[1].stop - 1 + ex
                        and ls[0].start - ey <= cy <= ls[0].stop - 1 + ey)):
                kept.append(cid)
        union = np.isin(comp_labels, kept)
        union_area = int(union.sum())
        ys, xs = np.nonzero(union)
        l, r, t, b = int(xs.min()), int(xs.max()), int(ys.min()), int(ys.max())
        frac = union_area / (sw * sh)
        bw, bh = (r - l + 1) / sw, (b - t + 1) / sh
        contrast = float(diff[union].mean() - diff[~union].mean()) \
            if (~union).any() else float(diff[union].mean())
        touches = sum([l <= 1, r >= sw - 2, t <= 1, b >= sh - 2])
        coherence = union_area / int(mask.sum()) if mask.sum() else 0.0
        area_score = frac * 20 if frac < 0.01 else 1.0 if frac <= 0.80 \
            else 0.75 if frac <= 0.93 else 0.35
        quality = (contrast * 3.0 + area_score + coherence * 0.6
                   - touches * 0.05
                   - (0.5 if bw > 0.97 and bh > 0.97 else 0.0))
        if quality <= best_quality:
            continue
        plausible = (0.006 <= frac <= 0.985 and (bw >= 0.05 or bh >= 0.08)
                     and contrast >= (0.018 if manual else 0.032)
                     and not (frac > 0.96 and contrast < 0.08))
        score = float(np.clip(0.22 + 0.58 * min(1.0, contrast / 0.30)
                              + 0.20 * coherence - 0.04 * touches, 0, 1))
        if not plausible and contrast < 0.032:
            reason = ("Object colour is too close to the surface. Use a "
                      "plain contrasting surface (white paper for dark "
                      "metal, dark mat for shiny metal).")
        elif not plausible and frac > 0.96:
            reason = "The part fills the whole frame. Move back a little."
        elif not plausible:
            reason = ("No distinct object found. Place one part on a "
                      "plain surface inside the frame.")
        elif touches >= 3:
            reason = ("Object detected (touching frame edges). Only the "
                      "object was inspected.")
        else:
            reason = "Object detected. Only the object was inspected."
        best_quality = quality
        mx = min(24.0, 0.03 * (r - l + 1) / scale)
        my = min(24.0, 0.03 * (b - t + 1) / scale)
        box = [max(guide[0], int(guide[0] + l / scale - mx)),
               max(guide[1], int(guide[1] + t / scale - my)),
               min(guide[2], int(guide[0] + (r + 1) / scale + mx)),
               min(guide[3], int(guide[1] + (b + 1) / scale + my))]
        best = {"found": bool(plausible),
                "score": score if plausible else min(score, 0.30),
                "reason": reason, "guide_box": list(guide),
                "object_box": box, "mask": union if plausible else None,
                "area_fraction": frac}
    if best is None:
        return {"found": False, "score": 0.0,
                "reason": ("No distinct object found. Place one part on a "
                           "plain contrasting surface inside the frame."),
                "guide_box": list(guide), "object_box": list(guide),
                "mask": None, "area_fraction": 0.0}
    return best


def _object_crop(img: Image.Image, seg: dict):
    box = tuple(seg["object_box"])
    crop = img.crop(box).convert("RGB")
    if not seg["found"] or seg["mask"] is None:
        return crop, None
    from scipy import ndimage
    gx0, gy0, gx1, gy1 = seg["guide_box"]
    mask_img = Image.fromarray((seg["mask"] * 255).astype(np.uint8))
    mw, mh = mask_img.size
    sub = mask_img.crop((
        int((box[0] - gx0) / max(1, gx1 - gx0) * mw),
        int((box[1] - gy0) / max(1, gy1 - gy0) * mh),
        int((box[2] - gx0) / max(1, gx1 - gx0) * mw),
        int((box[3] - gy0) / max(1, gy1 - gy0) * mh)))
    sub = sub.resize(crop.size, Image.NEAREST)
    mask_arr = ndimage.binary_dilation(np.asarray(sub) > 0, iterations=2)
    neutral = Image.new("RGB", crop.size, (NEUTRAL, NEUTRAL, NEUTRAL))
    crop = Image.composite(crop, neutral,
                           Image.fromarray((mask_arr * 255).astype(np.uint8)))
    return crop, mask_arr


def _mask_rows(seg: dict) -> list:
    if not seg["found"] or seg["mask"] is None:
        return []
    mask_img = Image.fromarray((seg["mask"] * 255).astype(np.uint8))
    if mask_img.width > 200:
        mask_img = mask_img.resize(
            (200, max(1, int(mask_img.height * 200 / mask_img.width))),
            Image.NEAREST)
    a = np.asarray(mask_img) > 0
    return ["".join("1" if v else "0" for v in row) for row in a]


def _grid_regions(crop, crop_mask, forest, classes, offset) -> list:
    rows = cols = 4
    w, h = crop.size
    crops, meta = [], []
    for r in range(rows):
        for c in range(cols):
            box = (c * w // cols, r * h // rows,
                   (c + 1) * w // cols, (r + 1) * h // rows)
            if crop_mask is not None:
                cell = crop_mask[box[1]:box[3], box[0]:box[2]]
                if cell.size == 0 or cell.mean() < 0.20:
                    continue
            crops.append(features_from_image(crop.crop(box)))
            meta.append((r, c, [box[0] + offset[0], box[1] + offset[1],
                                box[2] + offset[0], box[3] + offset[1]]))
    if not crops:
        return []
    proba = forest.proba(np.stack(crops))
    good_idx = classes.index("good") if "good" in classes else -1
    out = []
    for (r, c, box), p in zip(meta, proba):
        best = max((i for i in range(len(classes)) if i != good_idx),
                   key=lambda i: p[i])
        if p[best] >= 0.30 and p[best] > (p[good_idx] if good_idx >= 0 else 0):
            out.append({"row": r, "col": c, "rows": rows, "cols": cols,
                        "box": box, "defect": classes[best],
                        "prob": round(float(p[best]), 4)})
    return sorted(out, key=lambda x: -x["prob"])[:16]


def inspect_image(data: bytes, filename: str = "image",
                  category: str = "auto",
                  locked_category: str | None = None) -> dict:
    """Inspect one photo. RETAKE when no distinct object is found."""
    meta = _load_meta()
    if meta is None:
        raise RuntimeError(_meta_error or "models unavailable")
    cats = meta["categories"]
    img = Image.open(io.BytesIO(data)).convert("RGB")
    if max(img.size) > 1400:
        img.thumbnail((1400, 1400))
    seg = segment(img)
    base = {"filename": filename, "guide_box": seg["guide_box"],
            "object_box": seg["object_box"], "object_found": seg["found"],
            "detection_score": round(float(seg["score"]), 4),
            "detection_reason": seg["reason"],
            "object_mask_rows": _mask_rows(seg),
            "image_size": list(img.size)}
    if not seg["found"]:
        buf = io.BytesIO()
        thumb = img.copy()
        thumb.thumbnail((800, 800))
        thumb.save(buf, "JPEG", quality=80)
        return {**base, "verdict": "RETAKE", "defect_type": "no_object",
                "confidence": None, "category": None, "category_label": None,
                "category_confidence": None, "category_probabilities": {},
                "class_probabilities": {}, "regions": [],
                "note": "retake_no_object", "crop_jpeg": buf.getvalue()}
    crop, crop_mask = _object_crop(img, seg)
    auto = category == "auto" or category not in cats
    if auto:
        clf_classes = meta["category_classifier"]["classes"]
        p = _tta_proba(_forest("classifier"), crop)
        cat_probs = {c: float(v) for c, v in zip(clf_classes, p)}
        detected = max(cat_probs, key=cat_probs.get)
        cat_conf = cat_probs[detected]
        ranked = sorted(cat_probs.values(), reverse=True)
        margin = ranked[0] - ranked[1] if len(ranked) > 1 else 1.0
        used, note = detected, "auto"
        if locked_category in cats and detected != locked_category \
                and cat_conf < 0.75:
            used, note = locked_category, "auto_locked"
            cat_conf = cat_probs.get(used, 0.0)
        uncertain = cat_conf < 0.55 or margin < 0.12
    else:
        used, note, cat_conf, uncertain = category, "manual", 1.0, False
        cat_probs = {used: 1.0}
    cat_meta = cats[used]
    classes = cat_meta["classes"]
    forest = _forest(used)
    proba = _tta_proba(forest, crop)
    probs = {c: float(v) for c, v in zip(classes, proba)}
    good_p = probs.get("good", 0.0)
    defect_probs = {c: v for c, v in probs.items() if c != "good"}
    best_defect = max(defect_probs, key=defect_probs.get)
    pass_min = float(cat_meta.get("pass_min", 0.6))
    fail_min = float(cat_meta.get("fail_min", 0.6))
    if good_p >= pass_min:
        verdict, defect, conf = "PASS", "good", good_p
    elif defect_probs[best_defect] >= fail_min:
        verdict, defect, conf = "FAIL", best_defect, defect_probs[best_defect]
    elif good_p > defect_probs[best_defect]:
        verdict, defect, conf = "REVIEW", "good", good_p
    else:
        verdict, defect, conf = "REVIEW", best_defect, defect_probs[best_defect]
    if uncertain and verdict != "REVIEW":
        verdict = "REVIEW"
        note += "_uncertain_category"
    regions = [] if verdict == "PASS" else _grid_regions(
        crop, crop_mask, forest, classes,
        offset=(seg["object_box"][0], seg["object_box"][1]))
    buf = io.BytesIO()
    thumb = crop.copy()
    thumb.thumbnail((800, 800))
    thumb.save(buf, "JPEG", quality=80)
    return {**base, "verdict": verdict, "defect_type": defect,
            "confidence": round(float(conf), 4), "category": used,
            "category_label": cat_meta.get("label", used),
            "category_confidence": round(float(cat_conf), 4),
            "category_probabilities": {k: round(v, 4)
                                       for k, v in cat_probs.items()},
            "class_probabilities": {k: round(v, 4)
                                    for k, v in probs.items()},
            "regions": regions, "note": note,
            "crop_jpeg": buf.getvalue()}
