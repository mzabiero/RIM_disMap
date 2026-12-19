from __future__ import annotations
from typing import Any, Literal
import numpy as np

DeviceType = Literal["cpu", "cuda"]


def get_depth_map(
    device: DeviceType = "cuda",
    *args: Any,
    **kwargs: Any,
) -> tuple[np.ndarray, float, float | None]:
    """
    Zwraca krotkę (depth, total_s, kernel_s).
    Dla device='cpu' parametr kernel_s wynosi None.
    """
    if not isinstance(device, str):
        raise TypeError(
            "Pierwszy parametr 'device' musi być napisem ('cpu' lub 'cuda'), "
            f"otrzymano: {type(device).__name__}."
        )

    dev = device.strip().lower()

    if dev == "cpu":
        from stereovision_cpu import get_depth_map as _get_depth_map_cpu
        depth, elapsed_s = _get_depth_map_cpu(*args, **kwargs)
        return depth, elapsed_s, None

    if dev == "cuda":
        try:
            from stereovision_cuda import get_depth_map as _get_depth_map_cuda
        except ImportError as exc:
            raise RuntimeError(
                "Nie udało się załadować wersji CUDA — sprawdź, czy moduł "
                "Nanobind/CUDA jest skompilowany i dostępny w stereovision_cuda.py."
            ) from exc
        return _get_depth_map_cuda(*args, **kwargs)

    raise ValueError(f"Nieobsługiwane urządzenie: {device!r}. Wybierz 'cpu' albo 'cuda'.")
