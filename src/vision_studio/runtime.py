from __future__ import annotations

import json
import os
from pathlib import Path

from .security import apply_strict_offline_env, ensure_output_child_dir


def configure_local_runtime_paths(root: Path, workspace_root: Path | None = None) -> None:
    runtime_root = ensure_output_child_dir(root, "runtime", workspace_root)
    matplotlib_root = ensure_output_child_dir(runtime_root, "matplotlib", workspace_root)
    ultralytics_root = ensure_output_child_dir(runtime_root, "Ultralytics", workspace_root)
    os.environ["YOLO_CONFIG_DIR"] = str(runtime_root)
    os.environ["MPLCONFIGDIR"] = str(matplotlib_root)
    _write_ultralytics_offline_settings(ultralytics_root, runtime_root)
    apply_strict_offline_env()


def _write_ultralytics_offline_settings(ultralytics_root: Path, runtime_root: Path) -> None:
    settings = {
        "settings_version": "0.0.6",
        "datasets_dir": str(runtime_root / "datasets"),
        "weights_dir": str(runtime_root / "weights"),
        "runs_dir": str(runtime_root / "runs"),
        "uuid": "local-only",
        "sync": False,
        "api_key": "",
        "openai_api_key": "",
        "clearml": False,
        "comet": False,
        "dvc": False,
        "hub": False,
        "mlflow": False,
        "neptune": False,
        "raytune": False,
        "tensorboard": False,
        "wandb": False,
        "vscode_msg": False,
        "openvino_msg": False,
    }
    (ultralytics_root / "settings.json").write_text(json.dumps(settings, indent=2), encoding="utf-8")
