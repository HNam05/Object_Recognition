import importlib
import importlib.util

import pytest

from vision_studio.runtime import configure_local_runtime_paths


@pytest.mark.parametrize("module_name", ["cv2", "ultralytics", "mediapipe"])
def test_runtime_dependency_imports_when_installed(module_name: str, tmp_path) -> None:
    configure_local_runtime_paths(tmp_path / "outputs", tmp_path)
    if importlib.util.find_spec(module_name) is None:
        pytest.skip(f"{module_name} is not installed in this environment")

    importlib.import_module(module_name)
