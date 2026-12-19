import matplotlib.pyplot as plt
import numpy as np
import open3d as o3d

from stereovision import evaluate_depth, get_depth_map
from thor_stereo import ThorStereoEnv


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
    show_2d_preview: bool = True,
    show_gt_comparison: bool = False,
) -> None:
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
        pcd_gt = env.get_gt_point_cloud(frame, max_depth=max_depth)

    # 2. Wyznaczenie mapy głębi naszym SGM + pomiar czasu
    pred_depth, elapsed_s = get_depth_map(
        frame.left_gray,
        frame.right_gray,
        focal_px=frame.focal_px,
        baseline_m=frame.baseline_m,
        D=D,
        P1=P1,
        P2=P2,
        tau=tau,
    )

    # 3. Ewaluacja względem ground truth z AI2-THOR
    mse, rmse, coverage = evaluate_depth(pred_depth, frame.gt_depth, max_depth=max_depth)

    valid = np.isfinite(pred_depth) & (frame.gt_depth > 0.0) & (frame.gt_depth < max_depth)
    mae = float(np.mean(np.abs(pred_depth[valid] - frame.gt_depth[valid])))
    z_min = (frame.focal_px * frame.baseline_m) / (D - 1)

    print("-" * 55)
    print(f"Rozdzielczość : {width} x {height} | FOV: {fov}° | f: {frame.focal_px:.2f} px")
    print(f"Baseline (B)  : {baseline_m:.3f} m | D: {D} | Z_min: {z_min:.2f} m")
    print(f"Czas SGM (CPU): {elapsed_s:.3f} s ({elapsed_s * 1000:.1f} ms)")
    print(f"MSE           : {mse:.4f} m^2")
    print(f"RMSE          : {rmse:.4f} m")
    print(f"MAE           : {mae:.4f} m")
    print(f"Pokrycie      : {coverage:.2f}% poprawnych pikseli")
    print("-" * 55)

    # 4. Opcjonalny szybki podgląd 2D: widok z lewej kamery + głębia GT vs SGM
    if show_2d_preview:
        fig, axes = plt.subplots(1, 3, figsize=(15, 4.5), layout="constrained")
        axes[0].imshow(frame.left_rgb)
        axes[0].set_title("Lewa kamera (RGB)")

        cmap = plt.cm.turbo.copy()
        cmap.set_bad(color="black")

        im_gt = axes[1].imshow(frame.gt_depth, cmap=cmap, vmin=0, vmax=max_depth)
        axes[1].set_title("Ground Truth Depth [m]")

        axes[2].imshow(pred_depth, cmap=cmap, vmin=0, vmax=max_depth)
        axes[2].set_title(f"SGM Depth [m] (RMSE={rmse:.3f} m)")

        for ax in axes:
            ax.axis("off")

        fig.colorbar(im_gt, ax=axes[1:], shrink=0.85, label="Odległość [m]")
        plt.show()


    # 5. Interaktywna kolorowa chmura punktów 3D w Open3D
    pcd_sgm = depth_to_point_cloud(
        pred_depth,
        frame.left_rgb,
        focal_px=frame.focal_px,
        max_depth=max_depth,
    )
    print(f"Liczba punktów w chmurze 3D (SGM): {len(pcd_sgm.points)}")

    o3d.visualization.draw_geometries(
        [pcd_sgm],
        window_name=f"SGM 3D ({scene} | B={baseline_m}m | RMSE={rmse:.3f}m)",
    )

    # Opcjonalne drugie okno: nałożenie GT (zielony) vs SGM (czerwony)
    if show_gt_comparison:
        pcd_gt.paint_uniform_color([0.1, 0.85, 0.2])
        pcd_sgm_cmp = depth_to_point_cloud(
            pred_depth, frame.left_rgb, focal_px=frame.focal_px, max_depth=max_depth
        )
        pcd_sgm_cmp.paint_uniform_color([0.95, 0.2, 0.1])
        o3d.visualization.draw_geometries(
            [pcd_gt, pcd_sgm_cmp],
            window_name="Porównanie 3D: GT (zielony) vs SGM (czerwony)",
        )


if __name__ == "__main__":
    # Przykładowa pozycja w kuchni FloorPlan1 (ustaw None, by użyć domyślnej pozycji agenta)
    POSITION = {"x": -1.25, "y": 1.50, "z": -0.50}
    ROTATION = {"x": 0.0, "y": 70.0}  # x = pochylenie w dół, y = obrót w poziomie

    run_demo(
        scene="FloorPlan1",
        position=POSITION,
        rotation=ROTATION,
        baseline_m=0.10,
        D=64,
        P1=5,
        P2=30,
        max_depth=8.0,
        show_2d_preview=True,
        show_gt_comparison=False,  # zmień na True, aby zobaczyć nakładkę GT vs SGM
    )
