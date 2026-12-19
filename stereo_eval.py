from __future__ import annotations

import matplotlib.pyplot as plt
import numpy as np
import open3d as o3d

from stereovision import DeviceType, get_depth_map
from thor_stereo import ThorStereoEnv


def evaluate_depth(
    depth: np.ndarray,
    ref_depth: np.ndarray,
    max_depth: float | None = 10.0,
) -> dict[str, float]:
    """
    Porównuje mapę głębi `depth` względem mapy referencyjnej `ref_depth`
    (może to być zarówno GT z AI2-THOR, jak i wynik z wersji CPU).
    """
    valid = np.isfinite(depth) & np.isfinite(ref_depth) & (ref_depth > 0.0)
    if max_depth is not None:
        valid &= ref_depth < max_depth

    coverage = float(100.0 * np.mean(valid))
    if not np.any(valid):
        return {
            "mse": float("nan"),
            "rmse": float("nan"),
            "mae": float("nan"),
            "max_abs": float("nan"),
            "coverage": coverage,
        }

    diff = depth[valid] - ref_depth[valid]
    abs_diff = np.abs(diff)
    mse = float(np.mean(diff ** 2))
    return {
        "mse": mse,
        "rmse": float(np.sqrt(mse)),
        "mae": float(np.mean(abs_diff)),
        "max_abs": float(np.max(abs_diff)),
        "coverage": coverage,
    }


def depth_to_point_cloud(
    depth: np.ndarray,
    rgb_img: np.ndarray,
    focal_px: float,
    max_depth: float = 10.0,
) -> o3d.geometry.PointCloud:
    """Tworzy kolorową chmurę punktów 3D Open3D z mapy głębi [m] i obrazu RGB."""
    H, W = depth.shape
    cx, cy = W / 2.0, H / 2.0

    u, v = np.meshgrid(np.arange(W), np.arange(H))
    valid = np.isfinite(depth) & (depth > 0.0) & (depth < max_depth)

    Z = depth[valid]
    X = (u[valid] - cx) * Z / focal_px
    Y = -(v[valid] - cy) * Z / focal_px
    points = np.stack((X, Y, -Z), axis=-1)

    colors = rgb_img[valid].astype(np.float64) / 255.0

    pcd = o3d.geometry.PointCloud()
    pcd.points = o3d.utility.Vector3dVector(points)
    pcd.colors = o3d.utility.Vector3dVector(colors)
    return pcd


def run_demo(
    device: DeviceType = "cuda",
    scene: str = "FloorPlan1",
    position: dict | None = None,
    rotation: dict | None = None,
    baseline_m: float = 0.10,
    width: int = 640,
    height: int = 480,
    fov: float = 60.0,
    D: int = 64,
    P1: int = 5,
    P2: int = 30,
    tau: int = 1,
    max_depth: float = 8.0,
    warmup: bool = True,
    show_2d_preview: bool = True,
    show_3d: bool = True,
    show_gt_comparison: bool = False,
) -> dict[str, float]:
    # 1. Uruchomienie AI2-THOR i wykonanie pary zdjęć stereo w zadanej pozie
    with ThorStereoEnv(
        scene=scene,
        width=width,
        height=height,
        fov=fov,
        baseline_m=baseline_m,
    ) as env:
        default_pos = env.controller.last_event.metadata["cameraPosition"]
        print(f"Scena: {scene} | Domyślna pozycja kamery: {default_pos}")

        frame = env.capture(position=position, rotation=rotation)
        pcd_gt = env.get_gt_point_cloud(frame, max_depth=max_depth) if show_gt_comparison else None

    sgm_kwargs = dict(
        focal_px=frame.focal_px,
        baseline_m=frame.baseline_m,
        D=D,
        P1=P1,
        P2=P2,
        tau=tau,
    )

    # Rozgrzewka CUDA przed właściwym pomiarem czasu
    if device == "cuda" and warmup:
        get_depth_map("cuda", frame.left_gray, frame.right_gray, **sgm_kwargs)

    # 2. Wyznaczenie mapy głębi naszym SGM + pomiar czasu
    pred_depth, elapsed_s, kernel_s = get_depth_map(
        device,
        frame.left_gray,
        frame.right_gray,
        **sgm_kwargs,
    )

    # 3. Ewaluacja względem ground truth z AI2-THOR
    metrics = evaluate_depth(pred_depth, frame.gt_depth, max_depth=max_depth)
    z_min = (frame.focal_px * frame.baseline_m) / (D - 1)

    print("-" * 55)
    print(f"Urządzenie    : {device.upper()}")
    print(f"Rozdzielczość : {width} x {height} | FOV: {fov}° | f: {frame.focal_px:.2f} px")
    print(f"Baseline (B)  : {baseline_m:.3f} m | D: {D} | Z_min: {z_min:.2f} m")
    print(f"Czas (total)  : {elapsed_s:.4f} s ({elapsed_s * 1000:.2f} ms)")
    if kernel_s is not None:
        overhead_ms = (elapsed_s - kernel_s) * 1000.0
        print(f"Czas (kernel) : {kernel_s:.4f} s ({kernel_s * 1000:.2f} ms) | transfer/narzut: {overhead_ms:.2f} ms")
    print(f"MSE           : {metrics['mse']:.4f} m^2")
    print(f"RMSE          : {metrics['rmse']:.4f} m")
    print(f"MAE           : {metrics['mae']:.4f} m")
    print(f"Pokrycie      : {metrics['coverage']:.2f}% poprawnych pikseli")
    print("-" * 55)


    # 4. Opcjonalny szybki podgląd 2D: widok z lewej kamery + głębia GT vs SGM
    # 4. Opcjonalny podgląd 2D w układzie 2x3: L, R, GT / SGM, histogram błędu, |SGM - GT|
    if show_2d_preview:
        fig, axes = plt.subplots(2, 3, figsize=(16, 9), layout="constrained")
        cmap_depth = plt.cm.turbo.copy()
        cmap_depth.set_bad(color="black")

        cmap_err = plt.cm.magma.copy()
        cmap_err.set_bad(color="black")

        # Wiersz 1: L, R, GT
        axes[0, 0].imshow(frame.left_rgb)
        axes[0, 0].set_title("Lewa kamera (L)")

        if hasattr(frame, "right_rgb") and frame.right_rgb is not None:
            axes[0, 1].imshow(frame.right_rgb)
        else:
            axes[0, 1].imshow(frame.right_gray, cmap="gray")
        axes[0, 1].set_title("Prawa kamera (R)")

        im_gt = axes[0, 2].imshow(frame.gt_depth, cmap=cmap_depth, vmin=0, vmax=max_depth)
        axes[0, 2].set_title("Ground Truth [m]")

        # Wiersz 2: SGM, histogram błędu, |SGM - GT|
        axes[1, 0].imshow(pred_depth, cmap=cmap_depth, vmin=0, vmax=max_depth)
        axes[1, 0].set_title(
            f"SGM ({device.upper()}) — {elapsed_s * 1000:.1f} ms | RMSE={metrics['rmse']:.3f} m"
        )

        valid = np.isfinite(pred_depth) & (frame.gt_depth > 0.0) & (frame.gt_depth < max_depth)
        abs_err = np.full_like(pred_depth, np.nan, dtype=np.float32)
        abs_err[valid] = np.abs(pred_depth[valid] - frame.gt_depth[valid])

        if np.any(valid):
            err_vals = abs_err[valid]
            vmax_err = max(float(np.percentile(err_vals, 98)), 1e-3)
            axes[1, 1].hist(
                err_vals,
                bins=40,
                range=(0.0, vmax_err),
                color="#4c72b0",
                edgecolor="white",
                alpha=0.9,
            )
            axes[1, 1].axvline(metrics["mae"], color="orange", linestyle="--", linewidth=1.8, label=f"MAE={metrics['mae']:.3f} m")
            axes[1, 1].axvline(metrics["rmse"], color="crimson", linestyle=":", linewidth=1.8, label=f"RMSE={metrics['rmse']:.3f} m")
            axes[1, 1].legend(frameon=False, fontsize=9)
        else:
            vmax_err = 1.0

        axes[1, 1].set_title("Rozkład błędu |SGM - GT| (do 98. percentyla)")
        axes[1, 1].set_xlabel("Błąd bezwzględny [m]")
        axes[1, 1].set_ylabel("Liczba pikseli")
        axes[1, 1].grid(axis="y", alpha=0.3)

        im_err = axes[1, 2].imshow(abs_err, cmap=cmap_err, vmin=0.0, vmax=vmax_err)
        axes[1, 2].set_title(f"|SGM - GT| [m] (pokrycie={metrics['coverage']:.1f}%)")

        for ax in (axes[0, 0], axes[0, 1], axes[0, 2], axes[1, 0], axes[1, 2]):
            ax.axis("off")

        fig.colorbar(im_gt, ax=axes[0, 2], shrink=0.9, label="Głębia [m] (GT / SGM)")
        fig.colorbar(im_err, ax=axes[1, 2], shrink=0.9, label="Błąd |SGM - GT| [m]")
        plt.show()


    # 5. Interaktywna kolorowa chmura punktów 3D w Open3D
    if show_3d:
        pcd_sgm = depth_to_point_cloud(
            pred_depth,
            frame.left_rgb,
            focal_px=frame.focal_px,
            max_depth=max_depth,
        )
        print(f"Liczba punktów w chmurze 3D (SGM): {len(pcd_sgm.points)}")

        o3d.visualization.draw_geometries(
            [pcd_sgm],
            window_name=f"SGM 3D [{device.upper()}] ({scene} | B={baseline_m}m | RMSE={metrics['rmse']:.3f}m)",
        )

    if show_gt_comparison and pcd_gt is not None:
        pcd_gt.paint_uniform_color([0.1, 0.85, 0.2])
        pcd_sgm_cmp = depth_to_point_cloud(
            pred_depth, frame.left_rgb, focal_px=frame.focal_px, max_depth=max_depth
        )
        pcd_sgm_cmp.paint_uniform_color([0.95, 0.2, 0.1])
        o3d.visualization.draw_geometries(
            [pcd_gt, pcd_sgm_cmp],
            window_name=f"Porównanie 3D: GT (zielony) vs SGM {device.upper()} (czerwony)",
        )

    return {**metrics, "elapsed_s": elapsed_s}


def compare_cpu_cuda(
    scene: str = "FloorPlan1",
    position: dict | None = None,
    rotation: dict | None = None,
    baseline_m: float = 0.10,
    width: int = 640,
    height: int = 480,
    fov: float = 60.0,
    D: int = 64,
    P1: int = 5,
    P2: int = 30,
    tau: int = 1,
    max_depth: float = 8.0,
    cuda_runs: int = 5,
    show_2d_preview: bool = False,
) -> dict[str, object]:
    """Przechwytuje jedną klatkę z AI2-THOR i porównuje 1:1 wyniki oraz czas CPU vs CUDA."""
    with ThorStereoEnv(
        scene=scene,
        width=width,
        height=height,
        fov=fov,
        baseline_m=baseline_m,
    ) as env:
        frame = env.capture(position=position, rotation=rotation)

    sgm_kwargs = dict(
        focal_px=frame.focal_px,
        baseline_m=frame.baseline_m,
        D=D,
        P1=P1,
        P2=P2,
        tau=tau,
    )

    # CPU
    depth_cpu, time_cpu, _ = get_depth_map("cpu", frame.left_gray, frame.right_gray, **sgm_kwargs)

    # CUDA: rozgrzewka + mediana z kilku przebiegów
    get_depth_map("cuda", frame.left_gray, frame.right_gray, **sgm_kwargs)
    cuda_total_times: list[float] = []
    cuda_kernel_times: list[float] = []
    depth_cuda = None
    for _ in range(max(1, cuda_runs)):
        depth_cuda, t_total, t_kernel = get_depth_map(
            "cuda", frame.left_gray, frame.right_gray, **sgm_kwargs
        )
        cuda_total_times.append(t_total)
        cuda_kernel_times.append(t_kernel)

    time_cuda = float(np.median(cuda_total_times))
    time_kernel = float(np.median(cuda_kernel_times))
    overhead_ms = (time_cuda - time_kernel) * 1000.0

    # Ewaluacja: obie wersje vs GT oraz CUDA bezpośrednio vs CPU
    cpu_vs_gt = evaluate_depth(depth_cpu, frame.gt_depth, max_depth=max_depth)
    cuda_vs_gt = evaluate_depth(depth_cuda, frame.gt_depth, max_depth=max_depth)
    cuda_vs_cpu = evaluate_depth(depth_cuda, depth_cpu, max_depth=None)

    nan_mismatch = int(np.sum(np.isnan(depth_cuda) != np.isnan(depth_cpu)))
    speedup_total = time_cpu / time_cuda if time_cuda > 0 else float("inf")
    speedup_kernel = time_cpu / time_kernel if time_kernel > 0 else float("inf")

    print("=" * 64)
    print(f"PORÓWNANIE CPU vs CUDA | {scene} | {width}x{height} | D={D}")
    print("-" * 64)
    print(f"Czas CPU          : {time_cpu:.4f} s ({time_cpu * 1000:.2f} ms)")
    print(f"CUDA total (med.) : {time_cuda:.4f} s ({time_cuda * 1000:.2f} ms) [z {cuda_runs} prób]")
    print(f"CUDA kernel (med.): {time_kernel:.4f} s ({time_kernel * 1000:.2f} ms) | transfer/narzut: {overhead_ms:.2f} ms")
    print(f"Przyspieszenie    : {speedup_total:.1f}x (total) | {speedup_kernel:.1f}x (sam kernel)")
    print("-" * 64)
    print(f"CPU  vs GT        : RMSE={cpu_vs_gt['rmse']:.4f} m | MAE={cpu_vs_gt['mae']:.4f} m | pokrycie={cpu_vs_gt['coverage']:.2f}%")
    print(f"CUDA vs GT        : RMSE={cuda_vs_gt['rmse']:.4f} m | MAE={cuda_vs_gt['mae']:.4f} m | pokrycie={cuda_vs_gt['coverage']:.2f}%")
    print("-" * 64)
    print(f"CUDA vs CPU       : RMSE={cuda_vs_cpu['rmse']:.6f} m | MAE={cuda_vs_cpu['mae']:.6f} m | max_abs={cuda_vs_cpu['max_abs']:.6e} m")
    print(f"Różnice masek NaN : {nan_mismatch} pikseli")
    print("=" * 64)


    if show_2d_preview:
        fig, axes = plt.subplots(2, 3, figsize=(16, 9), layout="constrained")
        cmap_depth = plt.cm.turbo.copy()
        cmap_depth.set_bad(color="black")

        cmap_err = plt.cm.magma.copy()
        cmap_err.set_bad(color="black")

        # Wiersz 1: L, R, GT
        axes[0, 0].imshow(frame.left_rgb)
        axes[0, 0].set_title("Lewa kamera (L)")

        if hasattr(frame, "right_rgb") and frame.right_rgb is not None:
            axes[0, 1].imshow(frame.right_rgb)
        else:
            axes[0, 1].imshow(frame.right_gray, cmap="gray")
        axes[0, 1].set_title("Prawa kamera (R)")

        im_gt = axes[0, 2].imshow(frame.gt_depth, cmap=cmap_depth, vmin=0, vmax=max_depth)
        axes[0, 2].set_title("Ground Truth [m]")

        # Wiersz 2: CPU, CUDA, |CPU - CUDA|
        axes[1, 0].imshow(depth_cpu, cmap=cmap_depth, vmin=0, vmax=max_depth)
        axes[1, 0].set_title(f"CPU ({time_cpu * 1000:.1f} ms)")

        axes[1, 1].imshow(depth_cuda, cmap=cmap_depth, vmin=0, vmax=max_depth)
        axes[1, 1].set_title(f"CUDA ({time_cuda * 1000:.2f} ms)")

        abs_err = np.abs(depth_cpu - depth_cuda)
        im_err = axes[1, 2].imshow(abs_err, cmap=cmap_err)
        axes[1, 2].set_title(f"|CPU - CUDA| (max={cuda_vs_cpu['max_abs']:.2e} m)")

        for ax in axes.flat:
            ax.axis("off")

        fig.colorbar(im_gt, ax=axes[0, 2], shrink=0.9, label="Głębia [m] (GT / CPU / CUDA)")
        fig.colorbar(im_err, ax=axes[1, 2], shrink=0.9, label="Błąd bezwzględny [m]")
        plt.show()


    return {
        "time_cpu": time_cpu,
        "time_cuda_total": time_cuda,
        "time_cuda_kernel": time_kernel,
        "speedup_total": speedup_total,
        "speedup_kernel": speedup_kernel,
        "cpu_vs_gt": cpu_vs_gt,
        "cuda_vs_gt": cuda_vs_gt,
        "cuda_vs_cpu": cuda_vs_cpu,
        "nan_mismatch": nan_mismatch,
    }

