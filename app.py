"""Streamlit entry point: camera/upload -> defect type + verdict + record.

Records persist to Supabase (free tier) when SUPABASE_URL/SUPABASE_KEY are
in st.secrets; otherwise a local SQLite fallback keeps the app working
(ephemeral on Streamlit Cloud). See SETUP_DATABASE.md. No secrets in code.
"""
import csv
import hashlib
import io
from datetime import datetime
from pathlib import Path
from zoneinfo import ZoneInfo

import pandas as pd
import streamlit as st
from PIL import Image

import db
from inference import inspect_image, model_status

IST = ZoneInfo("Asia/Kolkata")

SAMPLES = sorted((Path(__file__).parent / "samples").glob("*.jpg"))
VERDICT_EMOJI = {"PASS": "✅", "REVIEW": "⚠️", "FAIL": "❌"}
VERDICT_HINDI = {"PASS": "PASS — ठीक है / OK", "REVIEW": "REVIEW — इंसान देखे / Human check",
                 "FAIL": "FAIL — खराब है / Defect found"}
VERDICT_COLOR = {"PASS": "#137333", "REVIEW": "#b06000", "FAIL": "#b3261e"}
DEFECT_HINDI = {"crazing": "crazing (बारीक दरारें)", "inclusion": "inclusion (अंदर गंदगी/कण)",
                "patches": "patches (धब्बे)", "pitted_surface": "pitted_surface (छोटे गड्ढे)",
                "rolled-in_scale": "rolled-in_scale (दबी हुई परत)",
                "scratches": "scratches (खरोंच)"}

st.set_page_config(page_title="Industrial Defect Inspection", layout="wide")
st.title("🔍 Industrial Defect Inspection — Metal Surface")
st.caption("Prototype for Indian manufacturing. Camera se photo kheenchon ya upload karo; "
           "model defect type batayega. Confidence ≥ 0.60 **FAIL**, "
           "< 0.60 **REVIEW** (human check). **PASS is never auto-issued** — "
           "training data (NEU) has no defect-free class.")

status = model_status()
if status["is_demo"]:
    st.warning("**Demo mode — trained model not loaded.** Verdicts come from a "
               "simple edge-density heuristic, not AI.")
    st.code(str(status.get("error") or "unknown load failure"))
    if st.button("Retry loading model"):
        st.rerun()
else:
    st.success(f"Model: RandomForest defect-type classifier · "
               f"classes: {', '.join(status['classes'])} · "
               "test accuracy 95.19% on NEU defect-type (research benchmark, "
               "not factory line performance)")
    st.caption(f"Loaded {status.get('model_path')} "
               f"({status.get('model_size')} bytes) · {status.get('versions')}")

db_config = db.get_config(st.secrets)
karkhana = st.text_input(
    "🏭 Karkhana ka naam / Factory name",
    placeholder="e.g. Sharma Metal Works, Seelampur",
    help="Har record ke saath save hoga, report isi naam se filter hogi.")
if db_config:
    st.caption("🗄️ Database: Supabase connected — records hamesha ke liye save honge.")
else:
    st.caption("🗄️ Database: local mode (Supabase setup nahi hai) — records is "
               "server par temporary save honge. Permanent ke liye "
               "SETUP_DATABASE.md dekho.")

st.subheader("📷 Camera se check karo / Live camera check")
st.caption("Piece ko safed kagaz/plate par rakho, achhi roshni mein photo kheenchon. "
           "Photo lete hi turant result aayega. / Place the part on white paper/plate "
           "in good light; result appears immediately after capture.")
camera_photo = st.camera_input("📷 Photo kheenchon / Take photo")

st.subheader("Ya photo upload karo / Or upload")
uploaded = st.file_uploader("Upload image(s)", type=["jpg", "jpeg", "png", "bmp", "webp"],
                            accept_multiple_files=True)

col1, col2 = st.columns(2)
run_upload = col1.button("Inspect uploaded", type="primary", disabled=not uploaded)
run_samples = col2.button("Try sample images", disabled=not SAMPLES)

items = []  # (filename, bytes, source)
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
            r = inspect_image(data, filename=name)
        except Exception as exc:
            r = {"filename": name, "verdict": "REVIEW", "defect_type": "unreadable_image",
                 "confidence": None, "mode": status["mode"], "is_demo": status["is_demo"],
                 "class_probabilities": {}, "error": str(exc)}
        r["_data"] = data
        record = db.make_record(r, source=source, karkhana=karkhana)
        ok, backend, err = db.save_record(record, db_config)
        r["_saved"] = (ok, backend, err)
        results.append(r)
    st.session_state["last"] = results

for r in st.session_state.get("last", []):
    with st.container(border=True):
        img_col, info_col = st.columns([1, 2])
        try:
            img_col.image(Image.open(io.BytesIO(r["_data"])),
                          caption=r["filename"], use_container_width=True)
        except Exception:
            img_col.write(r["filename"])
        conf_pct = (f"{r['confidence'] * 100:.0f}%" if isinstance(r["confidence"], (int, float))
                    else "—")
        info_col.markdown(
            f"<div style='background:{VERDICT_COLOR[r['verdict']]};color:white;"
            f"padding:18px;border-radius:12px;text-align:center;font-size:34px;"
            f"font-weight:800;line-height:1.2'>"
            f"{VERDICT_EMOJI[r['verdict']]} {VERDICT_HINDI[r['verdict']]}</div>",
            unsafe_allow_html=True)
        info_col.markdown(f"### Defect / खराबी: {DEFECT_HINDI.get(r['defect_type'], r['defect_type'])}")
        info_col.markdown(f"### Bharosa / Confidence: {conf_pct}")
        info_col.caption(r["filename"])
        saved = r.get("_saved")
        if saved:
            ok, backend, err = saved
            if ok and not err:
                info_col.caption(f"🗄️ Record save ho gaya ({backend})")
            elif ok:
                info_col.warning(f"Record local save hua. {err}")
            else:
                info_col.error(f"Record save nahi hua: {err}")
        if r["class_probabilities"]:
            order = ["crazing", "inclusion", "patches", "pitted_surface",
                     "rolled-in_scale", "scratches"]
            probs = {c: float(r["class_probabilities"].get(c, 0.0)) for c in order}
            ranked = sorted(probs.items(), key=lambda kv: kv[1], reverse=True)
            info_col.markdown("#### Sab 6 defect ka andaza / All 6 defect probabilities")
            info_col.caption("Ye % defect ki matra nahi hai. Ye model ke vote ka "
                             "hisaab hai, sab milakar 100%. Sabse zyada % wala upar hai. / "
                             "Percentages are model vote share, not amount of defect.")
            chart_df = pd.DataFrame(
                {"Defect": [DEFECT_HINDI.get(c, c) for c, _ in ranked],
                 "Percent (%)": [round(v * 100, 1) for _, v in ranked]}
            ).set_index("Defect")
            info_col.bar_chart(chart_df, horizontal=True)
            for cls, prob in ranked:
                info_col.markdown(f"**{DEFECT_HINDI.get(cls, cls)} — {prob * 100:.1f}%**")
                info_col.progress(min(max(prob, 0.0), 1.0))
        else:
            info_col.caption("6 defect probabilities demo mode mein nahi milti.")

st.divider()
st.subheader("📊 Report / Aaj ka hisaab")
records, report_backend, report_err = db.fetch_records(db_config, limit=1000)
if report_err:
    st.warning(report_err)
if karkhana.strip():
    records = [r for r in records
               if (r.get("karkhana") or "").strip().lower() == karkhana.strip().lower()]
    st.caption(f"Report sirf '{karkhana.strip()}' ke liye hai. "
               "Sab dekhne ke liye karkhana naam khaali kar do.")
st.caption(f"Data source: {report_backend} · kul {len(records)} record (latest 1000)")

if records:
    df = pd.DataFrame(records)
    df["created_at"] = pd.to_datetime(df["created_at"], utc=True, errors="coerce")
    df["time_ist"] = df["created_at"].dt.tz_convert(IST)
    today = datetime.now(IST).date()
    df_today = df[df["time_ist"].dt.date == today]
    counts = df_today["verdict"].value_counts()
    m = st.columns(4)
    m[0].metric("Aaj kul / Today total", len(df_today))
    m[1].metric("✅ PASS (aaj)", int(counts.get("PASS", 0)))
    m[2].metric("⚠️ REVIEW (aaj)", int(counts.get("REVIEW", 0)))
    m[3].metric("❌ FAIL (aaj)", int(counts.get("FAIL", 0)))

    if not df_today.empty:
        st.markdown("**Aaj kaun si kharabi zyada aayi / Today's defect distribution**")
        st.bar_chart(df_today["defect_type"].value_counts())

    st.markdown("**Recent records**")
    show = df.head(50).copy()
    show["time_ist"] = show["time_ist"].dt.strftime("%d %b %Y, %I:%M %p")
    st.dataframe(show[["time_ist", "karkhana", "source", "filename",
                       "verdict", "defect_type", "confidence"]],
                 use_container_width=True, hide_index=True)
    buf = io.StringIO()
    export = df.copy()
    export["created_at"] = export["created_at"].astype(str)
    export.drop(columns=["time_ist"], errors="ignore").to_csv(
        buf, index=False, quoting=csv.QUOTE_MINIMAL)
    st.download_button("⬇️ Download report CSV", buf.getvalue(),
                       "inspection-report.csv", "text/csv")
else:
    st.info("Abhi koi record nahi hai. Camera se photo kheenchon ya sample "
            "try karo, pehla record yahin dikhega.")

st.divider()
st.caption("Honesty note: NEU dataset is research-only / licence unclear; this is a "
           "demonstration prototype, not an industrial-grade or commercially "
           "validated inspection system. Pilot validation on factory images and "
           "lighting is required before any production use.")
