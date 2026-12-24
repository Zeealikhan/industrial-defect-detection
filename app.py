"""Streamlit entry point for the Hugging Face Space.

Upload metal surface image(s) -> defect type + confidence + verdict.
History is session-only (HF Space storage is ephemeral); export CSV.
"""
import csv
import io
from pathlib import Path

import pandas as pd
import streamlit as st
from PIL import Image

from inference import inspect_image, model_status

SAMPLES = sorted((Path(__file__).parent / "samples").glob("*.jpg"))
VERDICT_EMOJI = {"PASS": "✅", "REVIEW": "⚠️", "FAIL": "❌"}

st.set_page_config(page_title="Industrial Defect Inspection", layout="wide")
st.title("🔍 Industrial Defect Inspection — Metal Surface")
st.caption("Prototype for Indian manufacturing. Upload a metal surface photo; "
           "the model names the defect type. Confidence ≥ 0.60 **FAIL**, "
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

uploaded = st.file_uploader("Upload image(s)", type=["jpg", "jpeg", "png", "bmp", "webp"],
                            accept_multiple_files=True)

col1, col2 = st.columns(2)
run_upload = col1.button("Inspect uploaded", type="primary", disabled=not uploaded)
run_samples = col2.button("Try sample images", disabled=not SAMPLES)

items = []
if run_upload:
    items = [(f.name, f.getvalue()) for f in uploaded]
elif run_samples:
    items = [(p.name, p.read_bytes()) for p in SAMPLES]

if items:
    results = []
    for name, data in items:
        try:
            r = inspect_image(data, filename=name)
        except Exception as exc:
            r = {"filename": name, "verdict": "REVIEW", "defect_type": "unreadable_image",
                 "confidence": None, "mode": status["mode"], "is_demo": status["is_demo"],
                 "class_probabilities": {}, "error": str(exc)}
        r["_data"] = data
        results.append(r)
    st.session_state.setdefault("history", []).extend(
        [{k: v for k, v in r.items() if k != "_data"} for r in results])
    st.session_state["last"] = results

for r in st.session_state.get("last", []):
    with st.container(border=True):
        img_col, info_col = st.columns([1, 2])
        try:
            img_col.image(Image.open(io.BytesIO(r["_data"])),
                          caption=r["filename"], use_container_width=True)
        except Exception:
            img_col.write(r["filename"])
        info_col.markdown(f"### {VERDICT_EMOJI[r['verdict']]} {r['verdict']} — {r['filename']}")
        info_col.write(f"**Defect type:** `{r['defect_type']}` · "
                       f"**Confidence:** {r['confidence']}")
        if r["class_probabilities"]:
            info_col.bar_chart(pd.Series(r["class_probabilities"]))

history = st.session_state.get("history", [])
if history:
    st.divider()
    st.subheader("Session history")
    df = pd.DataFrame([{k: r.get(k) for k in
                        ("filename", "verdict", "defect_type", "confidence", "mode")}
                       for r in history])
    counts = df["verdict"].value_counts()
    m = st.columns(4)
    m[0].metric("Total inspected", len(df))
    m[1].metric("✅ PASS", int(counts.get("PASS", 0)))
    m[2].metric("⚠️ REVIEW", int(counts.get("REVIEW", 0)))
    m[3].metric("❌ FAIL", int(counts.get("FAIL", 0)))
    st.dataframe(df, use_container_width=True, hide_index=True)
    buf = io.StringIO()
    df.to_csv(buf, index=False, quoting=csv.QUOTE_MINIMAL)
    st.download_button("⬇️ Download history CSV", buf.getvalue(),
                       "inspection-history.csv", "text/csv")

st.divider()
st.caption("Honesty note: NEU dataset is research-only / licence unclear; this is a "
           "demonstration prototype, not an industrial-grade or commercially "
           "validated inspection system. Pilot validation on factory images and "
           "lighting is required before any production use.")
