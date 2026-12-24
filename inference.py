"""Metal surface defect-type inference for the Hugging Face Space.

RandomForest trained on NEU-DET (6 defect classes, all defective).
Verdict honesty: no defect-free class exists in training data, so this
model names the defect type and NEVER auto-PASSes a part.
confidence >= 0.60 -> FAIL; < 0.60 -> REVIEW (human check).
If the model file is missing/unloadable, a clearly labelled demo
edge-density heuristic is used instead (not AI, no accuracy claimed).
"""
from __future__ import annotations
import io
import platform
import threading
import traceback
from pathlib import Path
import numpy as np
from PIL import Image

_BASE = Path(__file__).resolve().parent
# Primary location in the GitHub repo; fallbacks cover a flattened upload.
_CANDIDATES = [_BASE / "models" / "classifier_rf.pkl",
               _BASE / "classifier_rf.pkl",
               Path.cwd() / "models" / "classifier_rf.pkl",
               Path.cwd() / "classifier_rf.pkl"]
MODEL_PATH = _CANDIDATES[0]
FAIL_MIN = 0.60
_lock = threading.Lock()
_state = {"loaded": False, "mode": "demo_heuristic", "model": None,
          "classes": None, "error": "model load not attempted yet",
          "model_path": None, "model_size": None, "attempts": 0}


def _versions() -> str:
    try:
        import sklearn
        sk = sklearn.__version__
    except Exception as exc:  # sklearn missing/broken is itself the diagnosis
        sk = f"unavailable ({type(exc).__name__}: {exc})"
    return (f"python {platform.python_version()}, numpy {np.__version__}, "
            f"scikit-learn {sk}")


def _ensure_loaded():
    """Load the RF bundle. Retryable: 'loaded' is set ONLY on success, so an
    interrupted first attempt (Streamlit rerun mid-unpickle) or a transient
    failure never sticks the app in demo mode with error=None."""
    if _state["loaded"]:
        return
    with _lock:
        if _state["loaded"]:
            return
        _state["attempts"] += 1
        path = next((p for p in _CANDIDATES if p.is_file()), None)
        if path is None:
            _state["error"] = ("classifier_rf.pkl not found; searched: "
                               + ", ".join(str(p) for p in _CANDIDATES)
                               + f" [{_versions()}]")
            return
        try:
            import pickle
            import sklearn  # noqa: F401  surface version/import errors clearly
            with open(path, "rb") as fh:
                bundle = pickle.load(fh)  # only our own trained model file
            model = bundle["model"]
            classes = [str(c) for c in bundle["classes"]]
            if not hasattr(model, "predict_proba") or not classes:
                raise ValueError(f"unexpected bundle: keys={list(bundle)}, "
                                 f"classes={classes}")
            _state.update(loaded=True, mode="rf_classifier", model=model,
                          classes=classes, error=None,
                          model_path=str(path), model_size=path.stat().st_size)
        except Exception:
            _state["error"] = (f"{path} present ({path.stat().st_size} bytes) "
                               f"but not loadable [{_versions()}]:\n"
                               + traceback.format_exc(limit=5))


def model_status():
    _ensure_loaded()
    return {"mode": _state["mode"], "is_demo": _state["mode"] == "demo_heuristic",
            "classes": _state["classes"],
            "error": _state["error"] if _state["loaded"]
                     else (_state["error"] or "unknown load failure"),
            "model_path": _state["model_path"],
            "model_size": _state["model_size"],
            "attempts": _state["attempts"], "versions": _versions()}


def rf_features(img: Image.Image) -> np.ndarray:
    """390-d HOG-lite + 16x16 features, identical to training."""
    im = np.asarray(img.convert("L").resize((64, 64)), dtype=np.float32) / 255
    gx = np.gradient(im, axis=1); gy = np.gradient(im, axis=0)
    mag = np.hypot(gx, gy); ang = (np.arctan2(gy, gx) + np.pi) / (2 * np.pi)
    feats = [im.mean(), im.std(), np.percentile(im, 10), np.percentile(im, 90),
             mag.mean(), mag.std()]
    for i in range(4):
        for j in range(4):
            m = mag[i*16:(i+1)*16, j*16:(j+1)*16].ravel()
            a = (ang[i*16:(i+1)*16, j*16:(j+1)*16].ravel() * 8).astype(int) % 8
            h = np.bincount(a, weights=m, minlength=8)
            feats.extend((h / (h.sum() + 1e-6)).tolist())
    feats.extend((np.asarray(
        Image.fromarray((im*255).astype(np.uint8)).resize((16, 16)),
        dtype=np.float32).ravel() / 255).tolist())
    return np.array(feats, dtype=np.float32).reshape(1, -1)


def inspect_image(data: bytes, filename: str = "image") -> dict:
    _ensure_loaded()
    img = Image.open(io.BytesIO(data)).convert("RGB")
    if _state["mode"] == "rf_classifier":
        proba = np.asarray(
            _state["model"].predict_proba(rf_features(img)), dtype=float)[0]
        classes = _state["classes"]
        best = int(np.argmax(proba)); conf = float(proba[best])
        return {"filename": filename,
                "verdict": "FAIL" if conf >= FAIL_MIN else "REVIEW",
                "defect_type": classes[best], "confidence": round(conf, 4),
                "mode": "rf_classifier", "is_demo": False,
                "class_probabilities": {c: round(float(p), 4)
                                        for c, p in zip(classes, proba)}}
    gray = np.asarray(img.convert("L").resize((256, 256)), dtype=np.float32) / 255.0
    grad = np.zeros_like(gray)
    grad[:, :-1] += np.abs(np.diff(gray, axis=1))
    grad[:-1, :] += np.abs(np.diff(gray, axis=0))
    edge = float((grad > 0.15).mean())
    score = 1.0 - float(np.exp(-9.0 * edge - 2.0 * float(grad.mean())))
    return {"filename": filename,
            "verdict": "PASS" if score < 0.35 else "FAIL" if score > 0.65 else "REVIEW",
            "defect_type": "demo_edge_density", "confidence": round(score, 4),
            "mode": "demo_heuristic", "is_demo": True,
            "class_probabilities": {}}
