# Security Policy

## Local-Only Runtime

AI Vision Studio is designed to run locally on this laptop. Runtime network use is blocked in Python with a socket guard, and Ultralytics is configured with:

```text
YOLO_OFFLINE=true
YOLO_AUTOINSTALL=false
ULTRALYTICS_OFFLINE=true
PYTHONNOUSERSITE=1
```

The runtime also writes an Ultralytics `settings.json` under
`outputs/runtime/Ultralytics/` with sync, HUB, and experiment integrations
disabled before importing YOLO.

Do not add runtime downloads, cloud APIs, telemetry, remote model URLs, or background update checks without an explicit security review.

## Model Trust

YOLO `.pt` files are loaded by PyTorch and must be treated as trusted artifacts. The app only accepts model files under `models/` and verifies SHA-256 before loading.

Accepted forms:

```text
models/yolo11n.pt + models/yolo11n.pt.sha256
models/yolo11n.pt --model-sha256 <64 hex chars>
```

Rejected forms include remote URLs, bare model names such as `yolo11n.pt`, path traversal, non-`.pt` files, and files outside `models/`.

Hand tracking intentionally uses the pinned `mediapipe==0.10.21` legacy hands backend from the locked environment and does not load a separate MediaPipe `.task` model at runtime. A local audit found that the newer MediaPipe Tasks wheel attempted native Clearcut telemetry during task-model loading. Do not switch this project to MediaPipe Tasks or `.task` models without a new security review and an operating-system-level network control story.

## Webcam Privacy

Frames stay in memory unless the user presses `s`. Screenshots are written only under `outputs/screenshots/` and contain the displayed annotated frame, including visible boxes, hand landmarks, hand trails, and HUD text. Do not add automatic recording, frame upload, or persistent frame logging.

Output paths must stay under `outputs/` and must not contain `..` path traversal segments, even when they would resolve back into the output directory.

Fruit Ninja assets are local PNG sprites only. Runtime loading is restricted to
`fruit_ninja_assets_split/fruit_ninja_assets_split/game_ready_128` and its
expected `whole_fruits`, `slices_all`, and `slices_by_fruit_guess` subfolders.
Remote, UNC/network, traversal, non-PNG, and external absolute asset paths are
rejected.

## Known Limits

The Python network guard blocks Python socket connections, but it is not an operating-system firewall and cannot fully police native extension code. This is why dependency versions are pinned and why MediaPipe Tasks is not used by default. Keep Windows firewall and camera permissions configured normally.
