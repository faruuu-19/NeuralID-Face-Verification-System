"""
app.py
======
Flask application that serves the Face-Nexus frontend and exposes the
existing face_verification backend through a small JSON API.
"""

from __future__ import annotations

import os
from pathlib import Path

from flask import Flask, jsonify, request, send_from_directory

from backend_service import run_verification


APP_DIR = Path(__file__).parent
FRONTEND_DIST = APP_DIR / "frontend" / "dist"

app = Flask(__name__)


@app.after_request
def add_api_headers(response):
    if request.path.startswith("/api/"):
        response.headers["Access-Control-Allow-Origin"] = "*"
        response.headers["Access-Control-Allow-Headers"] = "Content-Type"
        response.headers["Access-Control-Allow-Methods"] = "GET, POST, OPTIONS"
    return response


@app.route("/api/health", methods=["GET"])
def health():
    return jsonify(
        {
            "status": "ok",
            "frontendBuilt": (FRONTEND_DIST / "index.html").exists(),
        }
    )


@app.route("/api/verify", methods=["POST", "OPTIONS"])
def verify():
    if request.method == "OPTIONS":
        return ("", 204)

    cnic_file = request.files.get("cnic")
    selfie_file = request.files.get("selfie")

    if cnic_file is None or selfie_file is None:
        return jsonify({"error": "Both 'cnic' and 'selfie' image uploads are required."}), 400

    try:
        payload = run_verification(
            cnic_bytes=cnic_file.read(),
            selfie_bytes=selfie_file.read(),
            model_name=request.form.get("model"),
            detector_name=request.form.get("detector"),
            threshold=request.form.get("threshold"),
        )
    except Exception as exc:
        return jsonify({"error": str(exc)}), 500

    return jsonify(payload)


def serve_frontend(path: str):
    asset_path = FRONTEND_DIST / path
    if path and asset_path.exists() and asset_path.is_file():
        return send_from_directory(FRONTEND_DIST, path)

    index_file = FRONTEND_DIST / "index.html"
    if index_file.exists():
        return send_from_directory(FRONTEND_DIST, "index.html")

    return (
        "<h1>Frontend build not found.</h1>"
        "<p>Build the UI in <code>face_verification/frontend</code> first.</p>",
        503,
    )


@app.route("/", defaults={"path": ""})
@app.route("/<path:path>")
def spa(path: str):
    if path.startswith("api/"):
        return jsonify({"error": "Not found"}), 404
    return serve_frontend(path)


if __name__ == "__main__":
    host = os.environ.get("HOST", "0.0.0.0")
    port = int(os.environ.get("PORT", "8501"))
    debug = os.environ.get("DEBUG", "").lower() in {"1", "true", "yes"}
    app.run(host=host, port=port, debug=debug)
