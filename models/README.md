# Models

Place trusted local model files here. Runtime downloads are intentionally blocked.

Expected layout:

```text
models/yolo26n.pt
models/yolo26n.pt.sha256
```

The `.sha256` sidecar must contain the expected 64-character SHA-256 digest for the model file. Do not commit model weights.

Hand tracking currently uses the pinned MediaPipe legacy hands backend from the
locked Python environment. It does not require a separate `.task` model file.
