"""RetinaCare API (FastAPI).

  .venv\\Scripts\\python -m uvicorn backend.app.main:app --port 8000

Every model endpoint answers 503 with {"available": false, "reason": ...} until a trained
model is selected (see settings.py), so the frontend can say "not available yet".
"""
from __future__ import annotations

from contextlib import asynccontextmanager
from dataclasses import asdict

from fastapi import FastAPI, File, HTTPException, UploadFile
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import FileResponse, HTMLResponse, Response
from PIL import UnidentifiedImageError

from . import report, results_service
from .learn import ARTICLES
from .model_service import ModelService
from .settings import DISCLAIMER, load_settings
from .store import Store

MAX_UPLOAD = 20 * 1024 * 1024
ALLOWED_TYPES = {"image/jpeg", "image/png", "image/tiff", "image/bmp", "image/webp"}

state: dict = {}


@asynccontextmanager
async def lifespan(app: FastAPI):
    s = load_settings()
    state["settings"] = s
    state["model"] = ModelService(s)
    state["store"] = Store(s.db_path, s.uploads)
    yield


app = FastAPI(title="RetinaCare API", lifespan=lifespan)
app.add_middleware(CORSMiddleware, allow_origins=["http://localhost:5173", "http://127.0.0.1:5173"],
                   allow_methods=["*"], allow_headers=["*"])


def _model() -> ModelService:
    return state["model"]


def _require_model() -> ModelService:
    m = _model()
    if not m.status.available:
        raise HTTPException(503, detail={"available": False, "reason": m.status.reason})
    return m


@app.get("/api/health")
def health():
    return {"ok": True, "disclaimer": DISCLAIMER}


@app.get("/api/model")
def model_status():
    return {**asdict(_model().status), "disclaimer": DISCLAIMER}


@app.post("/api/analyze")
async def analyze(file: UploadFile = File(...)):
    m = _require_model()
    if file.content_type not in ALLOWED_TYPES:
        raise HTTPException(415, detail=f"Unsupported file type {file.content_type}. Use JPEG, PNG or TIFF.")
    data = await file.read()
    if len(data) > MAX_UPLOAD:
        raise HTTPException(413, detail="File larger than 20 MB.")
    try:
        results = m.predict(data)
    except (UnidentifiedImageError, OSError):
        raise HTTPException(400, detail="Could not read this file as an image.")
    a = state["store"].add(file.filename or "upload", data, m.status.run_id, m.status.smoke, results)
    return {**a, "disclaimer": DISCLAIMER}


@app.get("/api/analyses")
def list_analyses():
    return state["store"].list()


@app.get("/api/analyses/{aid}")
def get_analysis(aid: str):
    a = state["store"].get(aid)
    if a is None:
        raise HTTPException(404, detail="Analysis not found.")
    return {**a, "disclaimer": DISCLAIMER}


@app.delete("/api/analyses/{aid}")
def delete_analysis(aid: str):
    if not state["store"].delete(aid):
        raise HTTPException(404, detail="Analysis not found.")
    return {"deleted": aid}


@app.get("/api/analyses/{aid}/image")
def analysis_image(aid: str):
    data = state["store"].image_bytes(aid)
    if data is None:
        raise HTTPException(404, detail="Image not found.")
    return Response(report.png_of(_model().model_input_image(data)), media_type="image/png")


@app.get("/api/analyses/{aid}/gradcam/{code}")
def gradcam(aid: str, code: str, layer: str = "overlay"):
    m = _require_model()
    a = state["store"].get(aid)
    data = state["store"].image_bytes(aid)
    if a is None or data is None:
        raise HTTPException(404, detail="Analysis not found.")
    if a["run_id"] != m.status.run_id:
        raise HTTPException(409, detail=f"This analysis was made with {a['run_id']}; the served model is now "
                                        f"{m.status.run_id}. Analyse the image again to explain it.")
    try:
        png, score = m.gradcam_png(data, code, heat_only=(layer == "heat"))
    except KeyError:
        raise HTTPException(404, detail=f"Unknown label {code}.")
    return Response(png, media_type="image/png", headers={"X-Model-Score": f"{score:.6f}"})


@app.get("/api/analyses/{aid}/report", response_class=HTMLResponse)
def analysis_report(aid: str):
    a = state["store"].get(aid)
    data = state["store"].image_bytes(aid)
    if a is None:
        raise HTTPException(404, detail="Analysis not found.")
    img = report.png_of(_model().model_input_image(data)) if data else None
    # Grad-CAM (full overlay, nothing hidden) for the top label, only if the served model made this analysis
    cam = None
    m = _model()
    if data and m.status.available and a["run_id"] == m.status.run_id:
        res = sorted(a["results"], key=lambda r: -r["score"])
        top = next((r for r in res if r["above_threshold"]), res[0])
        try:
            cam = (top["code"], m.gradcam_png(data, top["code"])[0])
        except Exception:   # the report must still print without the map
            cam = None
    return report.render(a, asdict(m.status), img, cam)


@app.get("/api/dataset")
def dataset():
    r = state["settings"].results_root
    return {"overview": results_service.dataset_overview(r), "labels": results_service.label_table(r)}


# A fixed, real training image for the Dashboard (3rd image of the official training split).
SAMPLE_TRAIN_POSITION = 2


@app.get("/api/dataset/sample-image")
def sample_image():
    from retinacare.data.dataset import read_label_info, read_split_paths, split_indices, read_all_labels
    root = state["settings"].data_root
    try:
        rel = read_split_paths(root, "train")[SAMPLE_TRAIN_POSITION]
        row = split_indices(root, "train")[SAMPLE_TRAIN_POSITION]
        codes = read_label_info(root).codes
        labels = [codes[j] for j, v in enumerate(read_all_labels(root)[row]) if v]
        img = _model().model_input_image((root / rel).read_bytes())
    except (OSError, IndexError, StopIteration):
        raise HTTPException(404, detail="Dataset images are not available on this computer.")
    return Response(report.png_of(img), media_type="image/png",
                    headers={"X-Split": "train", "X-Labels": ",".join(labels)})


# "Try a sample": validation images listed in configs/demo_samples.json (scripts/pick_demo_samples.py).
# Only files that are in the official VALIDATION split are served; anything else is a 404.
def _samples() -> list[dict]:
    import json
    from retinacare.data.dataset import read_split_paths
    try:
        listed = json.loads(state["settings"].samples_path.read_text(encoding="utf-8"))
        val = set(read_split_paths(state["settings"].data_root, "val"))
    except (OSError, ValueError):
        return []
    if listed.get("split") != "val":
        return []
    root = state["settings"].data_root
    return [s for s in listed.get("samples", []) if s["path"] in val and (root / s["path"]).is_file()]


def _sample_bytes(filename: str) -> bytes:
    s = next((s for s in _samples() if s["filename"] == filename), None)
    if s is None:
        raise HTTPException(404, detail="Not a listed validation sample.")
    return (state["settings"].data_root / s["path"]).read_bytes()


@app.get("/api/samples")
def samples():
    return [{k: s[k] for k in ("filename", "kind", "caption", "true_labels")} for s in _samples()]


@app.get("/api/samples/{filename}/file")
def sample_file(filename: str):
    """The original file, so the app analyses exactly what an upload of it would give."""
    return Response(_sample_bytes(filename), media_type="image/tiff" if filename.endswith(".tiff") else "application/octet-stream")


@app.get("/api/samples/{filename}/image")
def sample_display(filename: str):
    return Response(report.png_of(_model().model_input_image(_sample_bytes(filename))), media_type="image/png")


@app.get("/api/samples/{filename}/gradcam/{code}")
def sample_gradcam(filename: str, code: str, layer: str = "overlay"):
    m = _require_model()
    data = _sample_bytes(filename)
    try:
        png, score = m.gradcam_png(data, code, heat_only=(layer == "heat"))
    except KeyError:
        raise HTTPException(404, detail=f"Unknown label {code}.")
    return Response(png, media_type="image/png", headers={"X-Model-Score": f"{score:.6f}"})


@app.get("/api/performance")
def performance():
    return results_service.performance(state["settings"].results_root)


@app.get("/api/figures/{sub}/{name}")
def figure(sub: str, name: str):
    if sub not in results_service.FIGURE_DIRS or "/" in name or "\\" in name or not name.endswith(".png"):
        raise HTTPException(404)
    path = state["settings"].results_root / sub / name
    if not path.is_file():
        raise HTTPException(404)
    return FileResponse(path, media_type="image/png")


@app.get("/api/learn")
def learn():
    return ARTICLES
