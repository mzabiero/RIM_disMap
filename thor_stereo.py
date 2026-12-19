from dataclasses import dataclass
import cv2
import numpy as np
import open3d as o3d
from ai2thor.controller import Controller


@dataclass
class StereoFrame:
    """Pojedyncze ujęcie stereo z AI2-THOR wraz z metadanymi kamery."""
    left_rgb: np.ndarray    # (H, W, 3) uint8 RGB
    right_rgb: np.ndarray   # (H, W, 3) uint8 RGB
    left_gray: np.ndarray   # (H, W) uint8 (gotowe pod compute_cost)
    right_gray: np.ndarray  # (H, W) uint8 (gotowe pod compute_cost)
    gt_depth: np.ndarray    # (H, W) float32, prawdziwa głębia w metrach (lewa kamera)
    focal_px: float
    baseline_m: float


class ThorStereoEnv:
    """
    Środowisko stereo na bazie AI2-THOR z parą wyrektyfikowanych kamer
    trzecioosobowych oraz generatorem referencyjnej chmury punktów 3D.
    """

    def __init__(
        self,
        scene: str = "FloorPlan1",
        width: int = 640,
        height: int = 480,
        fov: float = 60.0,
        baseline_m: float = 0.10,
    ):
        self.scene = scene
        self.width = width
        self.height = height
        self.fov = fov
        self.baseline_m = baseline_m

        # Unity definiuje fieldOfView jako PIONOWY kąt widzenia -> ogniskowa z height
        self.focal_px = (height / 2.0) / np.tan(np.deg2rad(fov / 2.0))

        self.controller = Controller(
            scene=scene,
            width=width,
            height=height,
            fieldOfView=fov,
            renderDepthImage=True,
        )

        # Startowa poza zestawu kamer = domyślna pozycja i orientacja oczu agenta
        meta = self.controller.last_event.metadata
        init_pos = dict(meta["cameraPosition"])
        init_rot = {
            "x": float(meta["agent"]["cameraHorizon"]),
            "y": float(meta["agent"]["rotation"]["y"]),
            "z": 0.0,
        }

        # Rejestrujemy dokładnie 2 kamery: id=0 (lewa) oraz id=1 (prawa)
        self.controller.step(
            action="AddThirdPartyCamera",
            position=init_pos,
            rotation=init_rot,
            fieldOfView=self.fov,
        )
        self.controller.step(
            action="AddThirdPartyCamera",
            position=self._right_camera_pos(init_pos, init_rot),
            rotation=init_rot,
            fieldOfView=self.fov,
        )

        self._last_frame: StereoFrame | None = None

    def _right_camera_pos(self, left_pos: dict, rotation: dict) -> dict:
        """
        Wylicza pozycję prawej kamery przesuniętej dokładnie o baseline_m w prawo
        względem osi patrzenia (dla roll = 0 oba obrazy są idealnie wyrektyfikowane).
        """
        yaw = np.deg2rad(rotation.get("y", 0.0))
        # W układzie Unity (+X prawo, +Y góra, +Z przód przy yaw=0)
        # lokalny wektor "w prawo" po obrocie o yaw to (cos(yaw), 0, -sin(yaw))
        return {
            "x": float(left_pos["x"] + self.baseline_m * np.cos(yaw)),
            "y": float(left_pos["y"]),
            "z": float(left_pos["z"] - self.baseline_m * np.sin(yaw)),
        }

    def set_pose(self, position: dict, rotation: dict) -> None:
        """Przestawia parę kamer stereo w zadane miejsce w scenie (roll wymuszany na 0)."""
        clean_rot = {
            "x": float(rotation.get("x", 0.0)),
            "y": float(rotation.get("y", 0.0)),
            "z": 0.0,
        }
        self.controller.step(
            action="UpdateThirdPartyCamera",
            thirdPartyCameraId=0,
            position=position,
            rotation=clean_rot,
            fieldOfView=self.fov,
        )
        self.controller.step(
            action="UpdateThirdPartyCamera",
            thirdPartyCameraId=1,
            position=self._right_camera_pos(position, clean_rot),
            rotation=clean_rot,
            fieldOfView=self.fov,
        )

    def capture(self, position: dict | None = None, rotation: dict | None = None) -> StereoFrame:
        """
        Cyka parę zdjęć stereo (opcjonalnie najpierw przestawiając kamery)
        i zwraca obrazy RGB, szarości oraz prawdziwą mapę głębi z lewej kamery.
        """
        if position is not None or rotation is not None:
            meta = self.controller.last_event.metadata
            pos = position if position is not None else dict(meta["cameraPosition"])
            rot = rotation if rotation is not None else {
                "x": float(meta["agent"]["cameraHorizon"]),
                "y": float(meta["agent"]["rotation"]["y"]),
                "z": 0.0,
            }
            self.set_pose(pos, rot)

        event = self.controller.last_event
        left_rgb = event.third_party_camera_frames[0].copy()
        right_rgb = event.third_party_camera_frames[1].copy()
        gt_depth = event.third_party_depth_frames[0].astype(np.float32).copy()

        # AI2-THOR zwraca RGB (nie BGR!) -> konwersja RGB2GRAY
        left_gray = cv2.cvtColor(left_rgb, cv2.COLOR_RGB2GRAY)
        right_gray = cv2.cvtColor(right_rgb, cv2.COLOR_RGB2GRAY)

        self._last_frame = StereoFrame(
            left_rgb=left_rgb,
            right_rgb=right_rgb,
            left_gray=left_gray,
            right_gray=right_gray,
            gt_depth=gt_depth,
            focal_px=self.focal_px,
            baseline_m=self.baseline_m,
        )
        return self._last_frame

    def get_gt_point_cloud(
        self,
        frame: StereoFrame | None = None,
        max_depth: float = 10.0,
        as_open3d: bool = True,
    ):
        """
        Zwraca rzeczywistą chmurę punktów 3D dla podanego (lub ostatniego) ujęcia.
        as_open3d=True  -> obiekt o3d.geometry.PointCloud (gotowy do draw_geometries)
        as_open3d=False -> krotka tablic NumPy (points [N, 3], colors [N, 3])
        """
        if frame is None:
            frame = self._last_frame if self._last_frame is not None else self.capture()

        depth = frame.gt_depth
        H, W = depth.shape
        cx, cy = W / 2.0, H / 2.0

        u, v = np.meshgrid(np.arange(W), np.arange(H))
        valid = np.isfinite(depth) & (depth > 0.0) & (depth < max_depth)

        Z = depth[valid]
        X = (u[valid] - cx) * Z / self.focal_px
        Y = -(v[valid] - cy) * Z / self.focal_px
        points = np.stack((X, Y, -Z), axis=-1)
        colors = frame.left_rgb[valid].astype(np.float64) / 255.0

        if not as_open3d:
            return points, colors

        pcd = o3d.geometry.PointCloud()
        pcd.points = o3d.utility.Vector3dVector(points)
        pcd.colors = o3d.utility.Vector3dVector(colors)
        return pcd

    def close(self) -> None:
        """Zamyka proces symulatora Unity."""
        self.controller.stop()

    def __enter__(self):
        return self

    def __exit__(self, exc_type, exc_val, exc_tb):
        self.close()
