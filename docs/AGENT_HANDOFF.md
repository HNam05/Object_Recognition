# Agent Handoff

## Current Goal

This project is a local-only webcam computer vision app with strict hardware-security priorities. Keep changes conservative and security-first.

## Commands

```powershell
$env:UV_CACHE_DIR = "$PWD\.uv-cache"
$env:UV_PYTHON_INSTALL_DIR = "$PWD\.uv-python"
uv sync --locked --extra dev
uv lock --check
uv run --locked python -m pytest
uv run --locked vision-studio --mode hands
```

Use `--mode hands` for a webcam smoke test that does not require a YOLO model. Use `--mode fusion --model models/yolo26n.pt` only when the model file and SHA-256 are available.

## Security Rules

Do not add network calls, remote model URLs, automatic downloads, telemetry, background services, or broad filesystem writes.

Keep outputs under `outputs/` and models under `models/`.

Do not commit model weights. Commit documentation, tests, and small source files only.

## Project Layout

`src/vision_studio/security.py` owns path boundaries, model trust checks, SHA-256 verification, strict offline environment, and the network guard.

`src/vision_studio/app.py` owns webcam lifecycle and runtime interaction.

`src/vision_studio/detectors.py` owns YOLO and MediaPipe adapters.

`tests/` should cover security rules before behavior is changed.

