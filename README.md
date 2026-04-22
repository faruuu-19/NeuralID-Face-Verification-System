# Face Verification System

This project now uses:

- the original `face_verification` backend logic from `src/`
- the Face-Nexus style frontend, built and served from `frontend/dist`
- a Flask entrypoint in `app.py` that exposes `/api/verify` and serves the UI

The previous Streamlit UI is preserved as `streamlit_ui_legacy.py`.

## Structure

```text
face_verification/
|-- app.py                   # Flask app + static frontend serving
|-- backend_service.py       # Thin adapter around the existing verifier pipeline
|-- streamlit_ui_legacy.py   # Old Streamlit UI kept for reference
|-- src/                     # Original backend logic
|-- frontend/                # Face-Nexus frontend source + built dist/
|-- outputs/                 # Cached SVMs and generated pair data
`-- experiments/             # Existing experiment runner
```

## Run the app

Install Python dependencies:

```bash
pip install -r requirements.txt
```

Start the combined app:

```bash
python app.py
```

By default it runs on `http://127.0.0.1:8501`.

## Frontend notes

The built Face-Nexus frontend is already in `frontend/dist`, so Node is not required just to run the app.

If you want to edit and rebuild the UI:

```bash
cd frontend
corepack pnpm install
corepack pnpm build
```

## Dataset

The backend still expects the LFW dataset in one of these locations:

- `face_verification/data/lfw/lfw-deepfunneled`
- `cnn_dataset/lfw-deepfunneled`
- `cnn_dataset/data/lfw/lfw-deepfunneled`

## API

`POST /api/verify`

Form fields:

- `cnic`: image file
- `selfie`: image file
- `model`: `FaceNet`, `ArcFace`, or `VGG-Face`
- `detector`: `MTCNN (recommended)` or `Haar Cascade (fast)`
- `threshold`: `0.0-1.0` or `0-100`

The response includes the backend score, cosine similarity, confidence, verdict, and cropped face previews used by the frontend.

## Verified locally

- Flask health endpoint returns `frontendBuilt: true`
- `/api/verify` works with sample LFW images
- the Face-Nexus frontend builds successfully into `frontend/dist`
