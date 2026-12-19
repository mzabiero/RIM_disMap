import numpy as np
import _sgm_cuda


def get_depth_map(
    left_img: np.ndarray,
    right_img: np.ndarray,
    focal_px: float,
    baseline_m: float,
    D: int = 64,
    P1: int = 5,
    P2: int = 30,
    tau: int = 1,
    doffs: float = 0.0,
) -> tuple[np.ndarray, float, float]:
    left_c = np.ascontiguousarray(left_img, dtype=np.uint8)
    right_c = np.ascontiguousarray(right_img, dtype=np.uint8)

    return _sgm_cuda.get_depth_map(
        left_c, right_c,
        float(focal_px), float(baseline_m),
        int(D), int(P1), int(P2),
        int(tau), float(doffs),
    )

