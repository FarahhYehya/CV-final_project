# Backend (FastAPI)

```powershell
cd backend
pip install -r requirements.txt
python -m uvicorn main:app --host 127.0.0.1 --port 8000
```

Interactive, typed API docs (Pydantic response models): http://127.0.0.1:8000/docs

## Structure

```
backend/
  main.py                create_app(): lifespan (load models once), CORS, routers, logging
  config.py              Settings: every path, limit and CORS origin; env overrides
  schemas.py             Pydantic response models for every JSON endpoint
  dependencies.py        Depends providers: settings, services, shared image input, recognize options
  core/
    errors.py            AppError -> InputError 400, NotFoundError 404, PayloadTooLargeError 413,
                         ServiceUnavailableError 503 + one exception handler ({"detail": ...})
    uploads.py           body parsing (multipart / urlencoded / JSON / raw image), size limit
                         enforced while streaming, content-type validation
    images.py            decode uploads, PNG/JPEG/data-URL encoding, resize for display
    paths.py             's05/03' parsing, path-traversal-safe dataset file resolution,
                         'D:\...\Georgia dataset\s01\01.jpg' -> 's01/01'
    params.py            loose form/JSON value coercion (bool, float, int, k lists)
    json_safe.py         NaN / Infinity -> null
    cache.py             thread-safe memoizing cache (optionally size-bounded, LRU)
    timing.py            elapsed ms, UTC timestamps
  routers/               thin HTTP layer, one module per area
    health.py  dataset.py  detection.py (detect + recognize)  model.py  performance.py
  services/              business logic (no FastAPI imports)
    container.py         load_model_services(): loads artifacts once, wires the services
    face_store.py        pca/faces_aligned.npz (aligned crops; faces_dataset.npz if absent) + split.npz (read-only)
    eigenspace.py        projection / reconstruction / gallery distances for any k
    dataset_service.py   subject catalogue, photos, thumbnails, crops, request input image
    detection_service.py detector.process_image -> DetectResult; aligns the box (align.py) for recognition
    recognition_service.py nearest training face per person, unknown threshold, reconstruction
    model_service.py     model summary (cached), reconstruction series
    performance_service.py metrics.json report, default EER threshold, start evaluation
    evaluation_job.py    thread-safe background job running run_evaluation.py (subprocess)
  detector.py  pca_recognizer.py  evaluation.py        project modules used by the services
  run_detection.py  run_pca.py  run_evaluation.py  compare_skin.py   scripts that build output/
  Georgia dataset/  templates/  output/                dataset, learned templates, generated artifacts
```

This folder is self-contained and is the Python root: run everything from here (no `__init__.py`
files; `core/`, `routers/` and `services/` are imported as `from core.x import ...`).

Request flow: router -> `Depends` (service from `app.state`, parsed input) -> service in
`run_in_threadpool` -> Pydantic model -> JSON. All model state is loaded once in the lifespan and only
read afterwards; the only mutable state (caches, evaluation job) is lock-protected and lives on
`app.state`.

## Configuration (env)

| Variable | Default | Meaning |
|---|---|---|
| `CV_METRICS_PATH` | `output/eval/metrics.json` | alternative metrics file |
| `CV_CORS_ORIGINS` | `localhost/127.0.0.1` ports 5173 and 4173 | comma separated allowed origins |
| `CV_MAX_UPLOAD_MB` | `10` | upload size limit (413 above it) |

Full endpoint list and app documentation: [../APP_README.md](../APP_README.md).
