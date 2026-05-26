from __future__ import annotations

import os
from pathlib import Path

from .security import apply_strict_offline_env, ensure_output_child_dir


def configure_local_runtime_paths(root: Path, workspace_root: Path | None = None) -> None:
    runtime_root = ensure_output_child_dir(root, "runtime", workspace_root)
    matplotlib_root = ensure_output_child_dir(runtime_root, "matplotlib", workspace_root)
    os.environ["YOLO_CONFIG_DIR"] = str(runtime_root)
    os.environ["MPLCONFIGDIR"] = str(matplotlib_root)
    apply_strict_offline_env()
