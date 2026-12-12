"""通用刚体变换工具（零 Isaac 依赖，纯 NumPy）。

模块职责：
  * 旋转矩阵 / 四元数 / 旋转向量之间的互转；
  * 齐次变换 4x4 的构造、求逆；
  * 左右手镜像矩阵 MIRROR_Y；
  * 姿态误差（旋转向量，单位 rad）与 slerp 插值。

约定（全包统一）：
  * 所有 4x4 齐次矩阵都是「列向量」约定：p_parent = T_parent_child @ p_child。
    （注意：USD 的 Gf.Matrix4d 是「行向量」约定，适配层读出后必须先转置，见 adapters/isaac_env.py。）
  * 四元数顺序统一为 wxyz（与 Isaac Sim / 同事脚本 quat_wxyz_to_matrix 一致）。
  * 角度在算法内部一律用 rad，只有写 USD 驱动时才转 deg。
"""
from __future__ import annotations

import math

import numpy as np

# 左手位姿 -> 右手位姿的镜像矩阵（桌子系 / 基座系下关于 xz 平面镜像，即 y -> -y）。
# 右手位姿 = MIRROR_Y @ 左手位姿 @ MIRROR_Y；两次镜像后行列式仍为 +1，是合法的刚体变换。
MIRROR_Y = np.diag([1.0, -1.0, 1.0, 1.0])


def rot_x(a: float) -> np.ndarray:
    """绕 x 轴旋转 a（rad）。"""
    c, s = math.cos(a), math.sin(a)
    return np.array([[1.0, 0.0, 0.0], [0.0, c, -s], [0.0, s, c]])


def rot_y(a: float) -> np.ndarray:
    """绕 y 轴旋转 a（rad）。"""
    c, s = math.cos(a), math.sin(a)
    return np.array([[c, 0.0, s], [0.0, 1.0, 0.0], [-s, 0.0, c]])


def rot_z(a: float) -> np.ndarray:
    """绕 z 轴旋转 a（rad）。"""
    c, s = math.cos(a), math.sin(a)
    return np.array([[c, -s, 0.0], [s, c, 0.0], [0.0, 0.0, 1.0]])


def rpy_matrix(r: float, p: float, y: float) -> np.ndarray:
    """URDF 的 rpy 约定：R = Rz(yaw) @ Ry(pitch) @ Rx(roll)（固定轴 XYZ）。"""
    return rot_z(y) @ rot_y(p) @ rot_x(r)


def axis_angle(axis, angle: float) -> np.ndarray:
    """Rodrigues 公式：绕单位轴 axis 旋转 angle（rad）的旋转矩阵。"""
    a = np.asarray(axis, dtype=float)
    a = a / np.linalg.norm(a)
    k = np.array([[0.0, -a[2], a[1]], [a[2], 0.0, -a[0]], [-a[1], a[0], 0.0]])
    return np.eye(3) + math.sin(angle) * k + (1.0 - math.cos(angle)) * (k @ k)


def make_T(R=None, p=None) -> np.ndarray:
    """由旋转 R(3x3) 与平移 p(3) 组装 4x4 齐次矩阵。"""
    T = np.eye(4)
    if R is not None:
        T[:3, :3] = R
    if p is not None:
        T[:3, 3] = np.asarray(p, dtype=float).reshape(3)
    return T


def inv_T(T: np.ndarray) -> np.ndarray:
    """刚体变换求逆：inv([R p; 0 1]) = [R^T  -R^T p; 0 1]（比 np.linalg.inv 更稳）。"""
    out = np.eye(4)
    out[:3, :3] = T[:3, :3].T
    out[:3, 3] = -T[:3, :3].T @ T[:3, 3]
    return out


def mirror_pose(T: np.ndarray) -> np.ndarray:
    """左手位姿镜像成右手位姿（关于 y=0 平面）。"""
    return MIRROR_Y @ T @ MIRROR_Y


def quat_wxyz_to_matrix(q) -> np.ndarray:
    """四元数（wxyz）-> 旋转矩阵。"""
    w, x, y, z = [float(v) for v in q]
    n = math.sqrt(w * w + x * x + y * y + z * z) or 1.0
    w, x, y, z = w / n, x / n, y / n, z / n
    return np.array([
        [1 - 2 * (y * y + z * z), 2 * (x * y - w * z), 2 * (x * z + w * y)],
        [2 * (x * y + w * z), 1 - 2 * (x * x + z * z), 2 * (y * z - w * x)],
        [2 * (x * z - w * y), 2 * (y * z + w * x), 1 - 2 * (x * x + y * y)],
    ])


def matrix_to_quat_wxyz(R: np.ndarray) -> np.ndarray:
    """旋转矩阵 -> 四元数（wxyz，w >= 0）。Shepperd 方法，数值稳定。"""
    m = np.asarray(R, dtype=float)
    tr = m[0, 0] + m[1, 1] + m[2, 2]
    if tr > 0.0:
        s = math.sqrt(tr + 1.0) * 2.0
        q = [0.25 * s, (m[2, 1] - m[1, 2]) / s, (m[0, 2] - m[2, 0]) / s, (m[1, 0] - m[0, 1]) / s]
    elif m[0, 0] > m[1, 1] and m[0, 0] > m[2, 2]:
        s = math.sqrt(1.0 + m[0, 0] - m[1, 1] - m[2, 2]) * 2.0
        q = [(m[2, 1] - m[1, 2]) / s, 0.25 * s, (m[0, 1] + m[1, 0]) / s, (m[0, 2] + m[2, 0]) / s]
    elif m[1, 1] > m[2, 2]:
        s = math.sqrt(1.0 + m[1, 1] - m[0, 0] - m[2, 2]) * 2.0
        q = [(m[0, 2] - m[2, 0]) / s, (m[0, 1] + m[1, 0]) / s, 0.25 * s, (m[1, 2] + m[2, 1]) / s]
    else:
        s = math.sqrt(1.0 + m[2, 2] - m[0, 0] - m[1, 1]) * 2.0
        q = [(m[1, 0] - m[0, 1]) / s, (m[0, 2] + m[2, 0]) / s, (m[1, 2] + m[2, 1]) / s, 0.25 * s]
    q = np.array(q)
    q /= np.linalg.norm(q)
    return q if q[0] >= 0.0 else -q


def rot_error(R: np.ndarray) -> np.ndarray:
    """旋转矩阵的旋转向量（轴 * 角，rad）。用作 IK 姿态误差：err = rot_error(R_target @ R_now^T)。"""
    q = matrix_to_quat_wxyz(R)
    v = q[1:]
    n = float(np.linalg.norm(v))
    if n < 1e-12:
        return np.zeros(3)
    return v / n * (2.0 * math.atan2(n, q[0]))


def rot_angle(R_a: np.ndarray, R_b: np.ndarray) -> float:
    """两个姿态之间的夹角（rad）。"""
    return float(np.linalg.norm(rot_error(R_a @ R_b.T)))


def slerp(R0: np.ndarray, R1: np.ndarray, s: float) -> np.ndarray:
    """姿态球面线性插值，s∈[0,1]。"""
    q0, q1 = matrix_to_quat_wxyz(R0), matrix_to_quat_wxyz(R1)
    if q0 @ q1 < 0.0:
        q1 = -q1
    ang = math.acos(float(np.clip(q0 @ q1, -1.0, 1.0)))
    if ang < 1e-6:
        q = q0
    else:
        q = (math.sin((1.0 - s) * ang) * q0 + math.sin(s * ang) * q1) / math.sin(ang)
    return quat_wxyz_to_matrix(q)


def yaw_of(R: np.ndarray) -> float:
    """旋转矩阵绕 z 的偏航角（rad），用于桌子/基座的平面朝向。"""
    return math.atan2(R[1, 0], R[0, 0])


def cosine_profile(i: int, n: int) -> float:
    """余弦缓入缓出插值系数 s = 0.5 - 0.5 cos(pi i / n)，起止速度为 0，避免关节冲击。"""
    if n <= 0:
        return 1.0
    return 0.5 - 0.5 * math.cos(math.pi * min(max(i, 0), n) / n)
