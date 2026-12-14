"""视觉感知模块：鱼眼去畸变 + 4 码 16 角点联合 SQPNP + LM 精修 + 多帧滤波 + 伸手前冻结锁姿。

模块职责（零 Isaac 依赖，严禁 import isaacsim）：
  1. 根据 `table_params.yaml` 中的 4 个 AprilTag（36h11，ID 10–13）3D 布局，按每个标签各自的
     `normal_table` 与 `up_table` 精确计算 ArUco 标准的 4 角点（TL, TR, BR, BL）3D 坐标；
  2. 移植 MuJoCo 版 `vision.py` 的核心检测链路：
       * 鱼眼去畸变 `cv2.fisheye.undistortImage(img, K, D, Knew=K)`（针孔模式可跳过）；
       * ArUco 亚像素角点检测（`CORNER_REFINE_SUBPIX`，`minMarkerPerimeterRate=0.01`）；
       * 至少检测到 2 个有效码（≥ 8 角点）才解算，使用 `SOLVEPNP_SQPNP` + `solvePnPRefineLM` 精修；
       * 校验重投影误差（默认 ≤ 3.0 px）；
  3. 补齐 MuJoCo 阶段缺失的工程环节（见交接报告 §4.2 P1-4）：
       * `PoseFilter`：多帧滑动窗口中值剔除野值 + 平移/旋转（四元数 SLERP）EMA 平滑滤波；
       * 伸手前冻结锁姿（`freeze()` / `unfreeze()`）：下蹲站稳复测收敛后冻结 `T_world_table`，
         防止手臂伸出遮挡标签或接触抖动污染抓取目标。

坐标系约定：
  * 相机光学系：+z 朝前（光轴），+x 朝右，+y 朝下（OpenCV 标准）。
  * USD 相机系（-z 朝前，+y 朝上）到光学系的翻转由 `adapters/isaac_env.py` 负责，本模块始终
    工作在光学系下。
"""
from __future__ import annotations

import math
from collections import deque
from dataclasses import dataclass

import numpy as np

from .transforms import make_T, matrix_to_quat_wxyz, quat_wxyz_to_matrix, rot_angle, slerp


def tag_corners_in_table(center_m, normal, up, tag_size_m: float) -> np.ndarray:
    """计算单个 AprilTag 在桌子坐标系下的 4 个角点（顺序：TL, TR, BR, BL，与 OpenCV ArUco 一致）。

    原理：从标签正面（+normal 方向）正视标签，上方为 +up，则右侧方向 right = up × normal。
    对 table_3 桌面标签：
      * 近端 ID 10/11：normal=(0,0,1), up=(+1,0,0) → right=(0,-1,0)，从机器人视角看正向可读；
      * 远端 ID 12/13：normal=(0,0,1), up=(-1,0,0) → right=(0,+1,0)，从远端机器人视角正向可读。
    """
    c = np.asarray(center_m, dtype=float).reshape(3)
    n = np.asarray(normal, dtype=float).reshape(3)
    n /= np.linalg.norm(n)
    u = np.asarray(up, dtype=float).reshape(3)
    u = u - np.dot(u, n) * n
    u /= np.linalg.norm(u)
    r = np.cross(u, n)
    r /= np.linalg.norm(r)
    h = 0.5 * float(tag_size_m)
    return np.vstack([
        c - h * r + h * u,   # TL（左上）
        c + h * r + h * u,   # TR（右上）
        c + h * r - h * u,   # BR（右下）
        c - h * r - h * u,   # BL（左下）
    ])


@dataclass
class FilterStats:
    """多帧位姿滤波器状态摘要。"""
    sample_count: int
    frozen: bool
    pos_std_mm: float
    rot_std_deg: float
    is_converged: bool


class PoseFilter:
    """多帧 6D 位姿滤波器：滑窗中值抗野值 + EMA/SLERP 平滑 + 伸手前冻结锁姿。"""

    def __init__(
        self,
        window_size: int = 7,
        ema_alpha: float = 0.35,
        converge_pos_mm: float = 3.0,
        converge_rot_deg: float = 0.5,
        min_samples: int = 3,
    ):
        self.window_size = max(1, int(window_size))
        self.ema_alpha = float(np.clip(ema_alpha, 0.05, 1.0))
        self.converge_pos_m = float(converge_pos_mm) * 1e-3
        self.converge_rot_rad = math.radians(float(converge_rot_deg))
        self.min_samples = max(1, int(min_samples))

        self._pos_buf: deque[np.ndarray] = deque(maxlen=self.window_size)
        self._quat_buf: deque[np.ndarray] = deque(maxlen=self.window_size)
        self._ema_pos: np.ndarray | None = None
        self._ema_R: np.ndarray | None = None
        self._frozen_pose: np.ndarray | None = None

    @property
    def is_frozen(self) -> bool:
        return self._frozen_pose is not None

    @property
    def current_pose(self) -> np.ndarray | None:
        if self._frozen_pose is not None:
            return self._frozen_pose.copy()
        if self._ema_pos is None or self._ema_R is None:
            return None
        return make_T(self._ema_R, self._ema_pos)

    def reset(self) -> None:
        """清空历史窗口并解除冻结（例如下肢下蹲完成后重新感知前调用）。"""
        self._pos_buf.clear()
        self._quat_buf.clear()
        self._ema_pos = None
        self._ema_R = None
        self._frozen_pose = None

    def freeze(self) -> np.ndarray:
        """伸手前冻结锁姿：锁定当前滤波后的 6D 位姿，后续 update() 不再修改输出。"""
        pose = self.current_pose
        if pose is None:
            raise RuntimeError("PoseFilter 尚未收到有效观测，无法冻结锁姿")
        self._frozen_pose = pose.copy()
        return self._frozen_pose.copy()

    def unfreeze(self, clear_history: bool = False) -> None:
        """解除冻结；clear_history=True 时同时清空滤波缓冲。"""
        self._frozen_pose = None
        if clear_history:
            self.reset()

    def update(self, T_raw: np.ndarray) -> tuple[np.ndarray, FilterStats]:
        """输入一帧新观测（4x4），返回 (滤波后位姿, 统计信息)。若已冻结则直接返回锁定位姿。"""
        if self._frozen_pose is not None:
            return self._frozen_pose.copy(), self.stats()

        p = np.asarray(T_raw[:3, 3], dtype=float).copy()
        q = matrix_to_quat_wxyz(T_raw[:3, :3])
        # 与窗口首个四元数保持同半球，防止 q 与 -q 混在一起取中值
        if self._quat_buf and float(np.dot(q, self._quat_buf[0])) < 0.0:
            q = -q

        self._pos_buf.append(p)
        self._quat_buf.append(q)

        # 1) 滑动窗口中值：天然剔除单帧 PnP 跳变 / 误检野值
        p_med = np.median(np.vstack(self._pos_buf), axis=0)
        q_med = np.median(np.vstack(self._quat_buf), axis=0)
        q_med /= np.linalg.norm(q_med)
        R_med = quat_wxyz_to_matrix(q_med)

        # 2) EMA（平移线性平滑，旋转使用四元数 SLERP 保证正交性）
        if self._ema_pos is None or self._ema_R is None:
            self._ema_pos = p_med
            self._ema_R = R_med
        else:
            a = self.ema_alpha
            self._ema_pos = (1.0 - a) * self._ema_pos + a * p_med
            self._ema_R = slerp(self._ema_R, R_med, a)

        return make_T(self._ema_R, self._ema_pos), self.stats()

    def stats(self) -> FilterStats:
        n = len(self._pos_buf)
        if n < 2 or self._ema_pos is None or self._ema_R is None:
            return FilterStats(n, self.is_frozen, 0.0, 0.0, n >= self.min_samples)
        pos_arr = np.vstack(self._pos_buf)
        pos_dists = np.linalg.norm(pos_arr - self._ema_pos[None, :], axis=1)
        rot_dists = np.array([rot_angle(quat_wxyz_to_matrix(q), self._ema_R) for q in self._quat_buf])
        pos_std = float(np.std(pos_dists))
        rot_std = float(np.std(rot_dists))
        converged = (
            n >= self.min_samples
            and pos_std <= self.converge_pos_m
            and rot_std <= self.converge_rot_rad
        )
        return FilterStats(
            sample_count=n,
            frozen=self.is_frozen,
            pos_std_mm=pos_std * 1000.0,
            rot_std_deg=math.degrees(rot_std),
            is_converged=converged,
        )


class TableDetector:
    """AprilTag 多码联合 PnP 桌子位姿检测器（移植自 MuJoCo 版 vision.py）。"""

    def __init__(self, table_cfg: dict):
        cam = table_cfg["camera"]
        tag_cfg = table_cfg["apriltag"]

        self.width, self.height = int(cam["resolution"][0]), int(cam["resolution"][1])
        self.K = np.array([
            [float(cam["fx"]), 0.0, float(cam["cx"])],
            [0.0, float(cam["fy"]), float(cam["cy"])],
            [0.0, 0.0, 1.0],
        ], dtype=np.float64)
        self.D = np.asarray(cam["distortion_k"], dtype=np.float64).reshape(4, 1)
        self.is_fisheye = bool(cam.get("is_fisheye", True))

        self.dict_name = str(tag_cfg["dictionary"])
        self.tag_size_m = float(tag_cfg["tag_size_m"])
        self.min_tags = int(tag_cfg.get("min_tags_for_pnp", 2))
        self.max_reproj_px = float(tag_cfg.get("max_reprojection_px", 3.0))

        # 预计算 4 个标签的 16 个 3D 角点（桌子坐标系）
        self.object_points: dict[int, np.ndarray] = {}
        for tid_raw, info in tag_cfg["tags"].items():
            tid = int(tid_raw)
            self.object_points[tid] = tag_corners_in_table(
                info["center_table_m"],
                info["normal_table"],
                info["up_table"],
                self.tag_size_m,
            )

        self._detector = None  # 延迟初始化 OpenCV 检测器（便于无 cv2 环境离线测试）

    def set_intrinsics(self, K: np.ndarray) -> None:
        """动态更新相机内参矩阵（如从 Isaac Sim Camera.get_intrinsics_matrix() 实时读取）。"""
        K_arr = np.asarray(K, dtype=np.float64).reshape(3, 3)
        self.K = K_arr.copy()

    def _ensure_cv2_detector(self):
        if self._detector is not None:
            return self._detector
        import cv2
        dictionary = cv2.aruco.getPredefinedDictionary(getattr(cv2.aruco, self.dict_name))
        params = cv2.aruco.DetectorParameters()
        params.cornerRefinementMethod = getattr(
            cv2.aruco, "CORNER_REFINE_APRILTAG", cv2.aruco.CORNER_REFINE_SUBPIX
        )
        params.cornerRefinementWinSize = 5
        params.minMarkerPerimeterRate = 0.004
        params.adaptiveThreshWinSizeMin = 3
        params.adaptiveThreshWinSizeMax = 23
        params.adaptiveThreshWinSizeStep = 4
        self._detector = cv2.aruco.ArucoDetector(dictionary, params)
        return self._detector

    def undistort(self, image: np.ndarray) -> np.ndarray:
        """若启用鱼眼模型，用出厂内参去畸变；针孔模式直接返回副本。"""
        if not self.is_fisheye:
            return image.copy()
        import cv2
        return cv2.fisheye.undistortImage(image, self.K, self.D, Knew=self.K)

    def estimate(self, image: np.ndarray) -> tuple[np.ndarray | None, np.ndarray, dict]:
        """从头部相机图像估计 `T_cam_table`（4x4，光学系下的桌子位姿）。

        返回：(T_cam_table 或 None, 叠加检测框的调试图, 诊断信息字典)。
        """
        import cv2

        detector = self._ensure_cv2_detector()
        undist = self.undistort(image)
        gray = cv2.cvtColor(undist, cv2.COLOR_BGR2GRAY) if undist.ndim == 3 else undist
        corners, ids, _ = detector.detectMarkers(gray)
        if ids is None:
            return None, undist, {"detected_ids": [], "reproj_px": float("inf")}

        obj_pts, img_pts, matched_ids = [], [], []
        for corner, tid in zip(corners, ids.ravel()):
            tid_int = int(tid)
            if tid_int in self.object_points:
                obj_pts.append(self.object_points[tid_int])
                img_pts.append(corner.reshape(4, 2))
                matched_ids.append(tid_int)

        if len(matched_ids) < self.min_tags:
            return None, undist, {"detected_ids": matched_ids, "reproj_px": float("inf")}

        obj = np.vstack(obj_pts).astype(np.float64)
        img = np.vstack(img_pts).astype(np.float64)

        # 多码联合 SQPNP + LM 精修（与 MuJoCo 版完全一致）
        ok, rvec, tvec = cv2.solvePnP(obj, img, self.K, None, flags=cv2.SOLVEPNP_SQPNP)
        if not ok:
            return None, undist, {"detected_ids": matched_ids, "reproj_px": float("inf")}
        rvec, tvec = cv2.solvePnPRefineLM(obj, img, self.K, None, rvec, tvec)

        # 重投影误差检查（剔除错误解）
        proj, _ = cv2.projectPoints(obj, rvec, tvec, self.K, None)
        reproj_px = float(np.mean(np.linalg.norm(proj.reshape(-1, 2) - img, axis=1)))
        if reproj_px > self.max_reproj_px:
            return None, undist, {"detected_ids": matched_ids, "reproj_px": reproj_px}

        R, _ = cv2.Rodrigues(rvec)
        pose = make_T(R, tvec.ravel())
        vis = cv2.aruco.drawDetectedMarkers(undist.copy(), corners, ids)
        return pose, vis, {"detected_ids": matched_ids, "reproj_px": reproj_px}
