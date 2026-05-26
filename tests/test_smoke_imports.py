import importlib
import importlib.util

import pytest

from vision_studio.runtime import configure_local_runtime_paths
from vision_studio.security import block_network_connections


@pytest.mark.parametrize("module_name", ["cv2", "ultralytics", "mediapipe"])
def test_runtime_dependency_imports_when_installed(module_name: str, tmp_path) -> None:
    configure_local_runtime_paths(tmp_path / "outputs", tmp_path)
    if importlib.util.find_spec(module_name) is None:
        pytest.skip(f"{module_name} is not installed in this environment")

    with block_network_connections():
        importlib.import_module(module_name)


def test_mediapipe_legacy_hands_backend_is_pinned(tmp_path) -> None:
    configure_local_runtime_paths(tmp_path / "outputs", tmp_path)
    if importlib.util.find_spec("mediapipe") is None:
        pytest.skip("mediapipe is not installed in this environment")

    with block_network_connections():
        mediapipe = importlib.import_module("mediapipe")

    assert mediapipe.__version__ == "0.10.21"
    assert hasattr(mediapipe.solutions, "hands")
