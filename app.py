"""Streamlit final version (2026-12-25): 7 metal-part categories.

Auto category detection + manual override + session category lock,
object segmentation with RETAKE (no verdict from background), 5-variant
TTA probabilities, coloured defect spots clipped to the object, full
history (every capture incl. RETAKE, with thumbnail), report with RETAKE
counted separately, and an examples gallery.

HONESTY: benchmark/proxy training data, several non-commercial licences;
PASS is provisional until pilot photos of a karkhana's own parts retrain
the models. Browser camera cannot control flash or tap-focus; the
Android app is the real checking tool, this web app is the demo.
"""
import base64
import csv
import hashlib
import io
import json
from datetime import datetime
from pathlib import Path
from zoneinfo import ZoneInfo

import streamlit as st
from PIL import Image, ImageDraw

import db
from inference import inspect_image, model_status

IST = ZoneInfo("Asia/Kolkata")
BASE = Path(__file__).parent
SAMPLES = sorted((BASE / "samples").glob("*.jpg"))
EXAMPLES_DIR = BASE / "examples"

VERDICT_STYLE = {
    "PASS": ("✅ PASS — theek hai / OK", "#137333"),
    "REVIEW": ("⚠️ REVIEW — insaan dekhe / Human check", "#b06000"),
    "FAIL": ("❌ FAIL — kharabi mili / Defect found", "#b3261e"),
    "RETAKE": ("📷 RETAKE — object nahi mila / No object detected", "#455a64"),
}
# English + simple Roman-Hindi gloss for every class in every category.
GLOSS = {
    "good": "good (theek hai)", "no_object": "no object (object nahi mila)",
    "color_defect": "color defect (rang kharab)",
    "head_damage": "head damage (sir/head toota)",
    "nut_defect": "nut defect (nut kharab)",
    "scratch": "scratch (kharonch)", "scratches": "scratches (kharonch)",
    "shape_damage": "shape damage (aakar bigda)",
    "thread_damage": "thread damage (choodi/dhaari tooti)",
    "bent": "bent (teda)", "contamination": "contamination (gandagi)",
    "contaminated": "contaminated (ganda)", "crazing": "crazing (bareek daraarein)",
    "glue": "glue (chipka hua)", "glue_strip": "glue strip (chipki patti)",
    "inclusion": "inclusion (andar kachra/kaan)",
    "patches": "patches (dhabbe)", "pitted_surface": "pitted surface (chhote gaddhe)",
    "pitting": "pitting (chhote gaddhe)",
    "rolled-in_scale": "rolled-in scale (dabi hui parat)",
    "thread_defect": "thread defect (dhaari kharabi)",
    "uneven": "uneven (ooncha-neecha)", "blowhole": "blowhole (hawa ka chhed)",
    "break": "break (toota hua)", "casting_defect": "casting defect (dhalai kharabi)",
    "crack": "crack (daraar)", "fray": "fray (kinara ghisa)",
    "gray_stroke": "gray stroke (bhoora nishan)",
    "oil_stain": "oil stain (tel ka daag)", "rough": "rough (khurdura)",
    "surface_defect": "surface defect (satah kharabi)",
    "deposits": "deposits (jama hua maal)",
    "discontinuities": "discontinuities (weld tooti hui)",
    "pores": "pores (chhote chhed)", "stains": "stains (daag)",
}
PALETTE = [(56, 189, 248), (167, 139, 250), (244, 114, 182),
           (250, 204, 21), (251, 146, 60), (0, 194, 168), (248, 113, 113),
           (163, 230, 53), (96, 165, 250), (232, 121, 249), (45, 212, 191),
           (252, 211, 77)]


def defect_rgb(name: str):
    if name == "good":
        return (34, 197, 94)
    return PALETTE[abs(hash(name)) % len(PALETTE)]


def overlay_image(data: bytes, result: dict) -> Image.Image:
    """Original photo, dimmed outside guide, defect spots clipped to the
    object mask, object outline. Coordinates in result are in the
    (possibly downscaled to 1400px) inspection image space."""
    orig = Image.open(io.BytesIO(data)).convert("RGB")
    img = orig.copy()
    iw, ih = result.get("image_size") or list(orig.size)
    sx, sy = img.width / iw, img.height / ih
    guide = result.get("guide_box")
    if guide:
        dim = Image.blend(img, Image.new("RGB", img.size, (0, 0, 0)), 0.55)
        hole = Image.new("L", img.size, 255)
        ImageDraw.Draw(hole).rectangle(
            [guide[0] * sx, guide[1] * sy, guide[2] * sx, guide[3] * sy],
            fill=0)
        img = Image.composite(dim, img, hole)
    layer = Image.new("RGBA", img.size, (0, 0, 0, 0))
    draw = ImageDraw.Draw(layer)
    for reg in result.get("regions", []):
        x0, y0, x1, y1 = reg["box"]
        box = [x0 * sx + 2, y0 * sy + 2, x1 * sx - 2, y1 * sy - 2]
        rgb = defect_rgb(reg["defect"])
        alpha = min(190, int(70 + reg["prob"] * 110))
        draw.rounded_rectangle(box, radius=14, fill=rgb + (alpha,),
                               outline=rgb + (255,), width=3)
        cx, cy = (box[0] + box[2]) / 2, (box[1] + box[3]) / 2
        r = min(box[2] - box[0], box[3] - box[1]) * 0.16
        draw.ellipse([cx - r, cy - r, cx + r, cy + r], fill=rgb + (235,))
        draw.text((box[0] + 6, box[1] + 4),
                  f"{reg['defect']} {reg['prob'] * 100:.0f}%",
                  fill=(255, 255, 255, 255), stroke_width=2,
                  stroke_fill=(0, 0, 0, 255))
    rows = result.get("object_mask_rows") or []
    if rows and guide:
        import numpy as np
        from PIL import ImageFilter, ImageOps
        mask_small = Image.fromarray(
            (np.array([[c == "1" for c in row] for row in rows],
                      dtype=np.uint8) * 255))
        gw = int((guide[2] - guide[0]) * sx)
        gh = int((guide[3] - guide[1]) * sy)
        mask_guide = mask_small.resize((max(gw, 1), max(gh, 1)), Image.NEAREST)
        full_mask = Image.new("L", img.size, 0)
        full_mask.paste(mask_guide, (int(guide[0] * sx), int(guide[1] * sy)))
        alpha = layer.split()[3]
        layer.putalpha(Image.composite(alpha, Image.new("L", img.size, 0),
                                       full_mask))
        img = Image.alpha_composite(img.convert("RGBA"), layer).convert("RGB")
        eroded = full_mask.filter(ImageFilter.MinFilter(5))
        edge = Image.composite(full_mask, Image.new("L", img.size, 0),
                               ImageOps.invert(eroded))
        edge = edge.filter(ImageFilter.MaxFilter(5))
        img = Image.composite(Image.new("RGB", img.size, (0, 242, 200)),
                              img, edge)
    else:
        img = Image.alpha_composite(img.convert("RGBA"), layer).convert("RGB")
    d = ImageDraw.Draw(img)
    if guide:
        x0, y0, x1, y1 = guide[0] * sx, guide[1] * sy, guide[2] * sx, guide[3] * sy
        for x in range(int(x0), int(x1), 36):
            d.line([x, y0, min(x + 18, x1), y0], fill=(250, 204, 21), width=3)
            d.line([x, y1, min(x + 18, x1), y1], fill=(250, 204, 21), width=3)
        for y in range(int(y0), int(y1), 36):
            d.line([x0, y, x0, min(y + 18, y1)], fill=(250, 204, 21), width=3)
            d.line([x1, y, x1, min(y + 18, y1)], fill=(250, 204, 21), width=3)
    obox = result.get("object_box")
    if obox and result.get("object_found"):
        d.rectangle([obox[0] * sx, obox[1] * sy, obox[2] * sx, obox[3] * sy],
                    outline=(255, 255, 255), width=3)
    return img


st.set_page_config(page_title="Industrial Defect Inspection", layout="wide")
st.title("🔍 Industrial Defect Inspection — 7 Categories")
st.caption(
    "Nut/bolt, sheet, cast, polished, machined, welded aur plated parts. "
    "Photo kheenchon ya upload karo: app pehle object ko background se alag "
    "karti hai, category khud pehchanti hai, phir sirf object check karti hai. "
    "Object na mile to **RETAKE** aayega, galat result nahi. "
    "Note: training benchmark/proxy photos par hai, PASS abhi provisional "
    "hai; asli pakka result karkhane ke apne parts ki pilot training ke baad "
    "aayega. Browser camera me flash/tap-focus nahi hota, wo Android app me hai.")

status = model_status()
cats = status.get("categories", {})
if status["is_demo"]:
    st.error("Model load nahi hua / Model unavailable")
    st.code(str(status.get("error") or "unknown"))
else:
    acc = " · ".join(f"{k} {v.get('test_accuracy', 0) * 100:.0f}%"
                     for k, v in cats.items())
    st.success(f"7 category models loaded (held-out benchmark accuracy: {acc}). "
               "Ye factory performance nahi hai.")
    st.caption(f"{status.get('versions')} · models load lazily per category")

db_config = db.get_config(st.secrets)
karkhana = st.text_input("🏭 Karkhana ka naam / Factory name",
                         placeholder="e.g. Sharma Metal Works, Seelampur")
st.caption("🗄️ Database: " + ("Supabase connected." if db_config else
           "local mode (temporary, reboot par saaf). Permanent ke liye "
           "SETUP_DATABASE.md dekho."))

cat_options = ["auto"] + list(cats.keys())
cat_labels = {"auto": "🤖 Auto detect (app khud pehchane)"}
for k, v in cats.items():
    cat_labels[k] = v.get("label", k)
selected_category = st.selectbox(
    "Part category (galat lage to khud chuno / manual override)",
    cat_options, format_func=lambda k: cat_labels.get(k, k))
locked = st.session_state.get("locked_category")
if locked and selected_category == "auto":
    st.info(f"🔒 Category lock: **{cat_labels.get(locked, locked)}** "
            "(Clear dabane par khulega, taaki same object par category flip na ho)")

tab_camera, tab_result, tab_history, tab_report, tab_examples = st.tabs(
    ["📷 Camera Check", "📊 Result / Graph", "🕘 History", "📈 Report",
     "🖼️ Examples"])

with tab_camera:
    st.subheader("📷 Photo check karo")
    st.markdown(
        "**Setup:** piece ko safed kagaz/matte plate par rakho (chamkeele "
        "piece ke liye dark mat), upar se barabar roshni, seedha flash "
        "mat maro. Piece photo ke beech wale hisse me rakho, aas-paas "
        "surface dikhni chahiye taaki app object ko alag pehchan sake.")
    if st.button("🧹 Clear — pichla result + category lock saaf karo",
                 use_container_width=True):
        st.session_state["last"] = []
        st.session_state["last_camera_hash"] = None
        st.session_state["locked_category"] = None
        st.session_state["cam_key"] = st.session_state.get("cam_key", 0) + 1
        st.success("Saaf ho gaya. Ab nayi photo lo.")
    camera_photo = st.camera_input(
        "📷 Photo kheenchon / Take photo",
        key=f"camera_{st.session_state.get('cam_key', 0)}")
    st.subheader("Ya photo upload karo / Or upload")
    uploaded = st.file_uploader("Upload image(s)",
                                type=["jpg", "jpeg", "png", "bmp", "webp"],
                                accept_multiple_files=True)
    col1, col2 = st.columns(2)
    run_upload = col1.button("Inspect uploaded", type="primary",
                             disabled=not uploaded)
    run_samples = col2.button("Try sample images", disabled=not SAMPLES)

items = []
if camera_photo is not None:
    data = camera_photo.getvalue()
    digest = hashlib.sha256(data).hexdigest()
    if st.session_state.get("last_camera_hash") != digest:
        st.session_state["last_camera_hash"] = digest
        items = [("camera-photo.jpg", data, "camera")]
if run_upload:
    items = [(f.name, f.getvalue(), "upload") for f in uploaded]
elif run_samples:
    items = [(p.name, p.read_bytes(), "sample") for p in SAMPLES]

if items:
    results = []
    for name, data, source in items:
        try:
            r = inspect_image(
                data, filename=name, category=selected_category,
                locked_category=st.session_state.get("locked_category"))
        except Exception as exc:
            r = {"filename": name, "verdict": "RETAKE",
                 "defect_type": "unreadable_image", "confidence": None,
                 "category": None, "category_confidence": None,
                 "detection_score": 0.0, "detection_reason": str(exc),
                 "class_probabilities": {}, "category_probabilities": {},
                 "regions": [], "note": "error", "crop_jpeg": None,
                 "object_found": False}
        if r.get("category") and selected_category == "auto":
            st.session_state["locked_category"] = r["category"]
        r["_data"] = data
        record = db.make_record(r, source=source, karkhana=karkhana)
        r["_saved"] = db.save_record(record, db_config)
        results.append(r)
    st.session_state["last"] = results

with tab_result:
    if not st.session_state.get("last"):
        st.info("Abhi koi result nahi. Camera Check tab me photo lo.")
    for r in st.session_state.get("last", []):
        with st.container(border=True):
            img_col, info_col = st.columns([1, 1])
            try:
                img_col.image(
                    overlay_image(r["_data"], r),
                    caption="Peela dabba = guide, hari outline = object, "
                            "rang sirf object par",
                    use_container_width=True)
            except Exception:
                img_col.write(r["filename"])
            if r.get("object_found"):
                img_col.success(
                    f"✅ Object mila (detection {r['detection_score'] * 100:.0f}%) "
                    "— sirf object check hua, background ignore.")
            else:
                img_col.warning(f"📷 {r.get('detection_reason', '')}")
            present = sorted({reg["defect"] for reg in r.get("regions", [])})
            if present:
                img_col.markdown("**Rang ka matlab / Colour legend:**")
                for dname in present:
                    rgb = defect_rgb(dname)
                    img_col.markdown(
                        f"<span style='color:rgb{rgb};font-size:20px'>●</span> "
                        f"{GLOSS.get(dname, dname)}", unsafe_allow_html=True)
                img_col.caption("Ye grid andaza hai, exact defect boundary nahi.")
            label, color = VERDICT_STYLE.get(r["verdict"], VERDICT_STYLE["REVIEW"])
            info_col.markdown(
                f"<div style='background:{color};color:white;padding:18px;"
                f"border-radius:12px;text-align:center;font-size:30px;"
                f"font-weight:800'>{label}</div>", unsafe_allow_html=True)
            if r["verdict"] == "RETAKE":
                info_col.markdown("### Object dobara saaf surface par rakh kar photo lo")
                info_col.caption(r.get("detection_reason", ""))
            else:
                defect_label = ("Koi defect nahi / No defect"
                                if r["verdict"] == "PASS"
                                else GLOSS.get(r["defect_type"], r["defect_type"]))
                if r["verdict"] == "REVIEW" and r["defect_type"] == "good":
                    defect_label = "Lagta hai theek hai, lekin bharosa PASS jitna nahi"
                info_col.markdown(f"### {defect_label}")
                conf = r.get("confidence")
                info_col.markdown(
                    f"### Bharosa / Confidence: "
                    f"{conf * 100:.0f}%" if isinstance(conf, (int, float))
                    else "### Bharosa / Confidence: —")
                cc = r.get("category_confidence")
                info_col.markdown(
                    f"**Category:** {r.get('category_label') or r.get('category')}"
                    + (f" ({cc * 100:.0f}% bharosa)" if isinstance(cc, (int, float)) else "")
                    + f" · note: {r.get('note', '')}")
            saved = r.get("_saved")
            if saved:
                ok, backend, err = saved
                if ok and not err:
                    info_col.caption(f"🗄️ History me save ho gaya ({backend})")
                elif ok:
                    info_col.warning(f"Save hua. {err}")
                else:
                    info_col.error(f"Save nahi hua: {err}")
            if r.get("category_probabilities"):
                info_col.markdown("#### Category ka andaza")
                for k, v in sorted(r["category_probabilities"].items(),
                                   key=lambda kv: -kv[1]):
                    info_col.markdown(f"**{cat_labels.get(k, k)} — {v * 100:.1f}%**")
                    info_col.progress(min(max(v, 0.0), 1.0))
            if r.get("class_probabilities"):
                info_col.markdown("#### Sab defect ka andaza / All probabilities")
                info_col.caption("Ye % defect ki matra nahi, model ke vote ka "
                                 "hisaab hai (5 variations ka average), "
                                 "sab milakar 100%.")
                for cls, prob in sorted(r["class_probabilities"].items(),
                                        key=lambda kv: -kv[1]):
                    info_col.markdown(
                        f"**{GLOSS.get(cls, cls)} — {prob * 100:.1f}%**")
                    info_col.progress(min(max(prob, 0.0), 1.0))

records, report_backend, report_err = db.fetch_records(db_config, limit=1000)
if karkhana.strip():
    records = [r for r in records
               if (r.get("karkhana") or "").strip().lower()
               == karkhana.strip().lower()]


def _time_ist(rec) -> str:
    try:
        dt = datetime.fromisoformat(str(rec.get("created_at")).replace(
            "Z", "+00:00"))
        return dt.astimezone(IST).strftime("%d %b %Y, %I:%M %p")
    except Exception:
        return str(rec.get("created_at", ""))


with tab_history:
    st.subheader("🕘 History — har capture, RETAKE bhi")
    if report_err:
        st.warning(report_err)
    st.caption(f"Data source: {report_backend} · kul {len(records)} record")
    if st.button("🗑 Poori history delete karo / Clear history", type="primary"):
        ok, backend, err = db.clear_records(db_config)
        if ok:
            st.success(f"History delete ho gayi ({backend}).")
            st.rerun()
        else:
            st.error(f"Delete nahi hua: {err}")
    if not records:
        st.info("Abhi koi history nahi hai.")
    for rec in records[:50]:
        with st.container(border=True):
            c1, c2, c3 = st.columns([1, 3, 1])
            thumb_b64 = rec.get("thumbnail_b64") or ""
            if thumb_b64:
                try:
                    c1.image(base64.b64decode(thumb_b64), width=140)
                except Exception:
                    c1.write("🖼️")
            else:
                c1.write("🖼️ (purana record, photo nahi)")
            conf = rec.get("confidence")
            conf_s = f"{float(conf) * 100:.0f}%" if conf is not None else "—"
            c2.markdown(
                f"**{rec.get('verdict', '')}** · "
                f"{GLOSS.get(rec.get('defect_type', ''), rec.get('defect_type', ''))} "
                f"· {conf_s}\n\n"
                f"{_time_ist(rec)} · {rec.get('category') or '—'} · "
                f"{rec.get('source', '')} · {rec.get('filename', '')}\n\n"
                f"Detection: {rec.get('detection_score')} · "
                f"{rec.get('detection_reason') or ''} · note: {rec.get('note') or rec.get('mode') or ''}")
            probs_raw = rec.get("probabilities") or ""
            if probs_raw:
                try:
                    probs = json.loads(probs_raw)
                    if probs:
                        c2.caption(" · ".join(
                            f"{GLOSS.get(k, k)} {v * 100:.0f}%"
                            for k, v in sorted(probs.items(),
                                               key=lambda kv: -kv[1])[:4]))
                except Exception:
                    pass
            if rec.get("id") is not None and c3.button(
                    "🗑 Delete", key=f"del_{rec['id']}"):
                ok, backend, err = db.delete_record(db_config, rec["id"])
                if ok:
                    st.success("Record delete ho gaya.")
                    st.rerun()
                else:
                    st.error(f"Delete nahi hua: {err}")

with tab_report:
    st.subheader("📈 Report / Aaj ka hisaab")
    if records:
        today = datetime.now(IST).date()
        todays = []
        for rec in records:
            try:
                dt = datetime.fromisoformat(
                    str(rec.get("created_at")).replace("Z", "+00:00"))
                if dt.astimezone(IST).date() == today:
                    todays.append(rec)
            except Exception:
                pass
        counts = {}
        for rec in todays:
            counts[rec.get("verdict", "")] = counts.get(rec.get("verdict", ""), 0) + 1
        real = counts.get("PASS", 0) + counts.get("REVIEW", 0) + counts.get("FAIL", 0)
        m = st.columns(5)
        m[0].metric("Aaj asal check", real)
        m[1].metric("✅ PASS", counts.get("PASS", 0))
        m[2].metric("⚠️ REVIEW", counts.get("REVIEW", 0))
        m[3].metric("❌ FAIL", counts.get("FAIL", 0))
        m[4].metric("📷 RETAKE (alag)", counts.get("RETAKE", 0))
        st.caption("RETAKE quality hisaab me nahi gina jata; wo sirf "
                   "photo/object na milne ka record hai.")
        defects = {}
        cats_count = {}
        for rec in todays:
            if rec.get("verdict") in ("FAIL", "REVIEW"):
                d = rec.get("defect_type", "")
                defects[d] = defects.get(d, 0) + 1
            if rec.get("category"):
                cats_count[rec["category"]] = cats_count.get(rec["category"], 0) + 1
        if defects:
            st.markdown("**Aaj kaun si kharabi zyada aayi**")
            st.bar_chart({GLOSS.get(k, k): v for k, v in defects.items()})
        if cats_count:
            st.markdown("**Category ke hisaab se check**")
            st.bar_chart(cats_count)
        buf = io.StringIO()
        fields = [f for f in db.FIELDS if f != "thumbnail_b64"]
        writer = csv.DictWriter(buf, fieldnames=fields, extrasaction="ignore")
        writer.writeheader()
        for rec in records:
            writer.writerow(rec)
        st.download_button("⬇️ Download report CSV", buf.getvalue(),
                           "inspection-report.csv", "text/csv")
    else:
        st.info("Abhi koi record nahi hai.")

with tab_examples:
    st.subheader("🖼️ Har category, har defect — asal training photos")
    st.caption("Ye wahi benchmark photos hain jinpar model train hua hai "
               "(kuch datasets non-commercial licence ke hain; ye sirf "
               "dekhne/samajhne ke liye hai, publish karne ke liye nahi).")
    sheets = sorted(EXAMPLES_DIR.glob("examples_*.jpg")) if EXAMPLES_DIR.exists() else []
    thumbs_root = EXAMPLES_DIR / "thumbs"
    if sheets:
        for sheet in sheets:
            st.markdown(f"### {sheet.stem.replace('examples_', '').title()}")
            st.image(str(sheet), use_container_width=True)
    elif thumbs_root.exists():
        for cat_dir in sorted(p for p in thumbs_root.iterdir() if p.is_dir()):
            st.markdown(f"### {cat_labels.get(cat_dir.name, cat_dir.name)}")
            imgs = sorted(cat_dir.glob("*.jpg"))
            cols = st.columns(4)
            for i, p in enumerate(imgs):
                cols[i % 4].image(str(p), caption=GLOSS.get(p.stem, p.stem),
                                  use_container_width=True)
    else:
        st.info("Examples abhi package me nahi hain.")

st.divider()
st.caption(
    "Honesty note: training data benchmark/proxy hai (MVTec, NEU, VisA, "
    "casting, weld, ball-screw aadi; kuch non-commercial licence). Ye demo/"
    "pilot prototype hai, factory-grade nahi. Bechne se pehle karkhane ke "
    "apne achhe/kharab parts ki photos se retrain zaroori hai.")
