from __future__ import annotations

import os
from pathlib import Path

from .security import apply_strict_offline_env, resolve_outputs_dir


def configure_local_runtime_paths(root: Path, workspace_root: Path | None = None) -> None:
    output_root = resolve_outputs_dir(root, workspace_root)
    runtime_root = output_root / "runtime"
    runtime_root.mkdir(parents=True, exist_ok=True)
    matplotlib_root = runtime_root / "matplotlib"
    matplotlib_root.mkdir(parents=True, exist_ok=True)
    os.environ["YOLO_CONFIG_DIR"] = str(runtime_root)
    os.environ["MPLCONFIGDIR"] = str(matplotlib_root)
    apply_strict_offline_env()
