"""纯 Python / NumPy 运动学与 IK（零 Isaac、零 MuJoCo 依赖）。

模块职责：
  1. 解析 `t800pro_43dof/urdf/serial_t800pro.urdf`（只读关节 origin / axis / limit，不需要网格）；
  2. 任意 link 的正运动学 FK（相对 LINK_BASE 基座系）与几何雅可比；
  3. `ChainIK`：阻尼最小二乘（DLS）位姿 IK，移植自 MuJoCo 版 ik.py 的算法：
       * 阻尼 λ = 1e-4，单步关节增量裁剪 0.3 rad；
       * 关节限位各向内收缩 0.05 rad（求解器永远不会把关节顶死在物理限位上）；
       * 零空间参考姿态项，增益 0.1 * min(1, |err| / 0.02)，随任务误差淡出，保证终点精确到达；
  4. `plan_branch()`：16 起点整链分支规划（approach → pregrasp → grasp → lift），
     对每个起点沿整条链一路解下去，按整条链「最坏」残差挑分支，防止落到 J14 肩滚转顶限位的坏分支；
  5. `limit_report()` / `joint_margins()`：报告关节离物理限位的余量（rad）。

可选后端：若环境里装了 Pinocchio，可以替换 FK/Jacobian 以提速；本文件默认纯 NumPy，保证 Windows 本地离线可跑。

坐标系：
  * 所有位姿都在 LINK_BASE（基座）坐标系下表达，列向量约定 p_base = T_base_link @ p_link；
  * URDF 中所有 link 的 rpy 都是 0 → 零位时各 link 坐标轴与基座平行。
"""
from __future__ import annotations

import math
import xml.etree.ElementTree as ET
from dataclasses import dataclass, field
from pathlib import Path

import numpy as np

from .transforms import axis_angle, make_T, rot_error, rpy_matrix

# ---------------------------------------------------------------------------
# 关节名（来自 URDF / keyboard_grasp_teleop.py，全包统一使用）
# ---------------------------------------------------------------------------
ARM_L = ["J13_SHOULDER_PITCH_L", "J14_SHOULDER_ROLL_L", "J15_SHOULDER_YAW_L",
         "J16_ELBOW_PITCH_L", "J17_ELBOW_YAW_L", "J18_WRIST_PITCH_L", "J19_WRIST_ROLL_L"]
ARM_R = ["J27_SHOULDER_PITCH_R", "J28_SHOULDER_ROLL_R", "J29_SHOULDER_YAW_R",
         "J30_ELBOW_PITCH_R", "J31_ELBOW_YAW_R", "J32_WRIST_PITCH_R", "J33_WRIST_ROLL_R"]
HAND_L = ["J20_THUMB_BASE_L", "J21_THUMB_MID_L", "J22_THUMB_TIP_L",
          "J23_INDEX_BASE_L", "J24_INDEX_TIP_L", "J25_MIDDLE_BASE_L", "J26_MIDDLE_TIP_L"]
HAND_R = ["J34_THUMB_BASE_R", "J35_THUMB_MID_R", "J36_THUMB_TIP_R",
          "J37_INDEX_BASE_R", "J38_INDEX_TIP_R", "J39_MIDDLE_BASE_R", "J40_MIDDLE_TIP_R"]
WRIST_JOINTS = ["J18_WRIST_PITCH_L", "J19_WRIST_ROLL_L", "J32_WRIST_PITCH_R", "J33_WRIST_ROLL_R"]
WRIST_LINK = {"L": "LINK_WRIST_ROLL_L", "R": "LINK_WRIST_ROLL_R"}
ARM = {"L": ARM_L, "R": ARM_R}
HAND = {"L": HAND_L, "R": HAND_R}
CAMERA_LINK = "LINK_O2S_LEFT_RGB"   # 头部 Odin2 左目 RGB 光学系（URDF 已给出 rpy=(-90°,0,-90°) → z 前 / y 下）
IK_LIMIT_MARGIN = 0.05              # rad，求解器限位内收量（防止解顶死在物理限位）


@dataclass
class Joint:
    name: str
    jtype: str
    parent: str
    child: str
    origin: np.ndarray            # 4x4，父 link -> 关节零位
    axis: np.ndarray              # 关节轴（子系表达，单位向量）
    lower: float = -math.pi
    upper: float = math.pi
    effort: float = 0.0


@dataclass
class URDFModel:
    """URDF 运动学与静态重力补偿模型（零 Isaac 依赖）。"""
    joints: dict = field(default_factory=dict)          # name -> Joint
    child_joint: dict = field(default_factory=dict)     # child link -> Joint
    link_inertials: dict = field(default_factory=dict)  # link -> (mass_kg, com_xyz_local)
    root: str = "LINK_BASE"

    @classmethod
    def load(cls, path: str | Path) -> "URDFModel":
        root = ET.parse(str(path)).getroot()
        model = cls()
        for lk in root.findall("link"):
            lname = lk.get("name")
            inert = lk.find("inertial")
            if lname and inert is not None:
                m_el = inert.find("mass")
                o_el = inert.find("origin")
                mass = float(m_el.get("value", "0.0")) if m_el is not None else 0.0
                com = np.array(
                    [float(v) for v in (o_el.get("xyz", "0 0 0") if o_el is not None else "0 0 0").split()],
                    dtype=float,
                )
                if mass > 0.0:
                    model.link_inertials[lname] = (mass, com)
        for j in root.findall("joint"):
            o = j.find("origin")
            xyz = [float(v) for v in (o.get("xyz", "0 0 0") if o is not None else "0 0 0").split()]
            rpy = [float(v) for v in (o.get("rpy", "0 0 0") if o is not None else "0 0 0").split()]
            a = j.find("axis")
            axis = np.array([float(v) for v in (a.get("xyz", "1 0 0") if a is not None else "1 0 0").split()])
            if np.linalg.norm(axis) < 1e-9:
                axis = np.array([1.0, 0.0, 0.0])
            lim = j.find("limit")
            joint = Joint(
                name=j.get("name"), jtype=j.get("type"),
                parent=j.find("parent").get("link"), child=j.find("child").get("link"),
                origin=make_T(rpy_matrix(*rpy), xyz), axis=axis / np.linalg.norm(axis),
                lower=float(lim.get("lower", -math.pi)) if lim is not None else -math.pi,
                upper=float(lim.get("upper", math.pi)) if lim is not None else math.pi,
                effort=float(lim.get("effort", 0.0)) if lim is not None else 0.0,
            )
            model.joints[joint.name] = joint
            model.child_joint[joint.child] = joint
        return model

    # ---- 运动学 -----------------------------------------------------------
    def path_to(self, link: str) -> list:
        """从基座到 link 的关节序列（含 fixed 关节），顺序：基座 -> link。"""
        chain = []
        cur = link
        while cur != self.root:
            j = self.child_joint.get(cur)
            if j is None:
                raise KeyError(f"link {link} is not connected to {self.root}")
            chain.append(j)
            cur = j.parent
        return chain[::-1]

    def fk(self, link: str, q: dict) -> np.ndarray:
        """T_base_link（4x4）。q：{关节名: rad}，缺省关节按 0 处理。"""
        T = np.eye(4)
        for j in self.path_to(link):
            T = T @ j.origin
            if j.jtype in ("revolute", "continuous"):
                T = T @ make_T(axis_angle(j.axis, float(q.get(j.name, 0.0))))
        return T

    def fk_with_axes(self, link: str, q: dict, active: list):
        """返回 (T_base_link, {active 关节: (轴在基座系, 关节原点在基座系)})，用于雅可比。"""
        T = np.eye(4)
        axes = {}
        for j in self.path_to(link):
            T = T @ j.origin
            if j.jtype in ("revolute", "continuous"):
                if j.name in active:
                    axes[j.name] = (T[:3, :3] @ j.axis, T[:3, 3].copy())
                T = T @ make_T(axis_angle(j.axis, float(q.get(j.name, 0.0))))
        return T, axes

    def jacobian(self, link: str, q: dict, active: list):
        """几何雅可比 6×n（上 3 行线速度，下 3 行角速度），基座系表达。"""
        T, axes = self.fk_with_axes(link, q, active)
        p = T[:3, 3]
        J = np.zeros((6, len(active)))
        for i, name in enumerate(active):
            if name not in axes:
                continue  # 该关节不在这条链上
            w, o = axes[name]
            J[:3, i] = np.cross(w, p - o)
            J[3:, i] = w
        return T, J

    def limits(self, names: list) -> tuple[np.ndarray, np.ndarray]:
        return (np.array([self.joints[n].lower for n in names]),
                np.array([self.joints[n].upper for n in names]))

    def efforts(self, names: list) -> np.ndarray:
        return np.array([self.joints[n].effort for n in names])

    def gravity_torques(
        self,
        joint_names: list[str],
        q: dict[str, float],
        g_base: tuple[float, float, float] | np.ndarray = (0.0, 0.0, -9.81),
        extra_link_masses: dict[str, tuple[float, tuple[float, float, float]]] | None = None,
    ) -> dict[str, float]:
        """计算静态重力补偿前馈力矩 τ_ff（N·m，纯 NumPy 解析计算，供实机 PD 与官方 PD 仿真使用）。

        物理定义：τ_ff,j = -∑_{L ∈ desc(j)} ((p_com,L - o_j) × (m_L · g_base)) · w_j = +∂U/∂q_j，
        施加在电机前馈项 feed_forward_torque 后与重力矩严格抵消，消除软 PD 下的手臂自重静差。
        """
        g_vec = np.asarray(g_base, dtype=float).reshape(3)
        target_set = set(joint_names)

        # 一次性遍历树求出所有 link 位姿与目标关节的基座系轴线/原点
        children_map: dict[str, list[Joint]] = {}
        for j in self.joints.values():
            children_map.setdefault(j.parent, []).append(j)

        T_link: dict[str, np.ndarray] = {self.root: np.eye(4, dtype=float)}
        joint_geom: dict[str, tuple[np.ndarray, np.ndarray]] = {}
        desc_links: dict[str, list[str]] = {n: [] for n in joint_names}

        def _dfs(parent_link: str, active_ancestors: list[str]) -> None:
            T_p = T_link[parent_link]
            for j in children_map.get(parent_link, ()):
                T_j = T_p @ j.origin
                next_anc = active_ancestors
                if j.jtype in ("revolute", "continuous"):
                    if j.name in target_set:
                        joint_geom[j.name] = (T_j[:3, :3] @ j.axis, T_j[:3, 3].copy())
                        next_anc = active_ancestors + [j.name]
                    T_c = T_j @ make_T(axis_angle(j.axis, float(q.get(j.name, 0.0))))
                else:
                    T_c = T_j
                T_link[j.child] = T_c
                if j.child in self.link_inertials or (extra_link_masses and j.child in extra_link_masses):
                    for anc in next_anc:
                        desc_links[anc].append(j.child)
                _dfs(j.child, next_anc)

        _dfs(self.root, [])

        taus: dict[str, float] = {}
        for jn in joint_names:
            if jn not in joint_geom:
                taus[jn] = 0.0
                continue
            w_j, o_j = joint_geom[jn]
            tau_val = 0.0
            for lk in desc_links[jn]:
                T_l = T_link[lk]
                if lk in self.link_inertials:
                    mass, com_local = self.link_inertials[lk]
                    p_com = T_l[:3, :3] @ com_local + T_l[:3, 3]
                    tau_val -= float(np.dot(np.cross(p_com - o_j, mass * g_vec), w_j))
                if extra_link_masses and lk in extra_link_masses:
                    ex_mass, ex_com = extra_link_masses[lk]
                    p_ex = T_l[:3, :3] @ np.asarray(ex_com, dtype=float) + T_l[:3, 3]
                    tau_val -= float(np.dot(np.cross(p_ex - o_j, float(ex_mass) * g_vec), w_j))
            eff = float(self.joints[jn].effort)
            if eff > 0.0:
                tau_val = float(np.clip(tau_val, -0.8 * eff, 0.8 * eff))
            taus[jn] = tau_val
        return taus


class ChainIK:
    """一条运动链（关节列表 -> 末端 link）的 DLS 位姿 IK。

    与 MuJoCo 版的差异只在后端：雅可比由本文件的 URDF FK 计算，算法与参数完全一致。
    """

    def __init__(self, model: URDFModel, joints: list, link: str, posture: dict,
                 fixed_q: dict | None = None, margin: float = IK_LIMIT_MARGIN):
        self.model = model
        self.joints = list(joints)
        self.link = link
        lo, hi = model.limits(self.joints)
        # 【安全限位】求解器边界 = 物理限位各向内收 margin（默认 0.05 rad ≈ 2.9°）
        self.lo, self.hi = lo + margin, hi - margin
        self.phys_lo, self.phys_hi = lo, hi
        self.q_nominal = np.array([float(posture.get(n, 0.0)) for n in self.joints])
        self.fixed_q = dict(fixed_q or {})   # 非本链关节的固定值（如 J12 躯干、头部）
        # 预烘焙运动链，避免 IK 迭代内部反复查表和构字典（纯 NumPy 提速约 5~10 倍）
        self._chain = self.model.path_to(self.link)
        self._active_idx = {n: i for i, n in enumerate(self.joints)}
        self._chain_steps = []
        for j in self._chain:
            if j.jtype in ("revolute", "continuous"):
                idx = self._active_idx.get(j.name, -1)
                fixed_ang = float(self.fixed_q.get(j.name, 0.0)) if idx < 0 else 0.0
                self._chain_steps.append((j.origin, j.axis, idx, fixed_ang))
            else:
                self._chain_steps.append((j.origin, None, -2, 0.0))

    def _qdict(self, q: np.ndarray) -> dict:
        d = dict(self.fixed_q)
        d.update({n: float(v) for n, v in zip(self.joints, q)})
        return d

    def _fk_jac_fast(self, q: np.ndarray):
        """使用预烘焙运动链同时计算末端位姿 T(4x4) 与几何雅可比 J(6xN)。"""
        T = np.eye(4)
        n = len(self.joints)
        ws = [None] * n
        os_ = [None] * n
        for origin, axis, idx, fixed_ang in self._chain_steps:
            T = T @ origin
            if idx == -2:
                continue
            if idx >= 0:
                ws[idx] = T[:3, :3] @ axis
                os_[idx] = T[:3, 3].copy()
                ang = float(q[idx])
            else:
                ang = fixed_ang
            if ang != 0.0:
                R = axis_angle(axis, ang)
                T[:3, :3] = T[:3, :3] @ R
        p = T[:3, 3]
        J = np.zeros((6, n))
        for i in range(n):
            if ws[i] is not None:
                J[:3, i] = np.cross(ws[i], p - os_[i])
                J[3:, i] = ws[i]
        return T, J

    def fk(self, q: np.ndarray) -> np.ndarray:
        T, _ = self._fk_jac_fast(np.asarray(q, float))
        return T

    def solve(self, q0: np.ndarray, position: np.ndarray, rotation: np.ndarray,
              max_iter: int = 40, seeds=None, posture=None) -> tuple[np.ndarray, float, float]:
        """返回 (q, 位置残差[m], 姿态残差[rad])；seeds 给多起点时取 err_pos + 0.2*err_rot 最小者。"""
        if seeds is None:
            return self._descend(np.asarray(q0, float), position, rotation, max_iter, posture)
        best = None
        for seed in seeds:
            cand = self._descend(np.clip(seed, self.lo, self.hi), position, rotation, max_iter, posture)
            if best is None or cand[1] + 0.2 * cand[2] < best[1] + 0.2 * best[2]:
                best = cand
        return best

    def _descend(self, q: np.ndarray, position, rotation, max_iter, posture):
        q = np.clip(q.copy(), self.lo, self.hi)
        q_nom = self.q_nominal if posture is None else np.asarray(posture, float)
        damping = 1e-4                       # DLS 阻尼 λ（与 MuJoCo 版一致）
        eye6 = np.eye(6)
        eye_n = np.eye(len(q))
        for _ in range(max_iter):
            T, J = self._fk_jac_fast(q)
            err_pos = position - T[:3, 3]
            err_rot = rot_error(rotation @ T[:3, :3].T)   # 姿态误差：旋转向量（rad）
            if np.linalg.norm(err_pos) < 1e-4 and np.linalg.norm(err_rot) < 1e-3:
                break
            err = np.concatenate([err_pos, err_rot])
            # 阻尼最小二乘：dq = J^T (J J^T + λI)^-1 e
            J_pinv = J.T @ np.linalg.inv(J @ J.T + damping * eye6)
            dq = J_pinv @ err
            # 零空间参考姿态项：只在任务零空间里把关节拉向参考姿态（肘部不乱飘），
            # 增益随任务误差淡出，奇异附近也能精确收敛到目标。
            gain = 0.1 * min(1.0, float(np.linalg.norm(err)) / 0.02)
            dq += gain * (eye_n - J_pinv @ J) @ (q_nom - q)
            q = np.clip(q + np.clip(dq, -0.3, 0.3), self.lo, self.hi)   # 单步裁剪 0.3 rad + 限位
        T = self.fk(q)
        return (q, float(np.linalg.norm(position - T[:3, 3])),
                float(np.linalg.norm(rot_error(rotation @ T[:3, :3].T))))

    def random_seeds(self, count: int, rng_seed: int = 7) -> list:
        """分支规划起点：参考姿态 + count 个在求解器边界内均匀采样的随机起点。"""
        rng = np.random.default_rng(rng_seed)
        return [self.q_nominal.copy()] + [self.lo + rng.random(len(self.lo)) * (self.hi - self.lo)
                                          for _ in range(count)]

    def joint_margins(self, q: np.ndarray) -> np.ndarray:
        """每个关节离**物理**限位的最小余量（rad，正数 = 未顶限位）。"""
        return np.minimum(q - self.phys_lo, self.phys_hi - q)

    def limit_report(self, q: np.ndarray) -> str:
        """列出已经顶到求解器边界（物理限位内收 0.05 rad）的关节。"""
        hits = []
        for name, v, lo, hi in zip(self.joints, q, self.lo, self.hi):
            if v <= lo + 1e-4:
                hits.append(f"{name}@{v:+.3f}(下界)")
            elif v >= hi - 1e-4:
                hits.append(f"{name}@{v:+.3f}(上界)")
        return " ".join(hits) if hits else "无"


class ArmIK(ChainIK):
    """单臂 7 自由度 IK：J13..J19 -> LINK_WRIST_ROLL_*，躯干 J12 / 头部固定。"""

    def __init__(self, model: URDFModel, side: str, posture: dict, fixed_q: dict | None = None):
        fixed = {"J12_TORSO_YAW": float(posture.get("J12_TORSO_YAW", 0.0))}
        fixed.update(fixed_q or {})
        super().__init__(model, ARM[side], WRIST_LINK[side], posture, fixed)
        self.side = side


# T800 Pro 左右臂 7 关节镜像符号（来自 keyboard_grasp_teleop.py L81 与 URDF 轴向校验）
ARM_MIRROR_SIGNS = np.array([1.0, -1.0, -1.0, 1.0, -1.0, 1.0, -1.0], dtype=float)


def _anti_twist_penalty(q: np.ndarray, q_mirror_ref: np.ndarray | None = None) -> float:
    """生理防反拧与双臂对称分支惩罚：在可达解中优先选择不反拧、左右镜像对称的分支。

    权重保持在 0.01~0.03 量级，仅在误差相近的多个可达分支间择优，
    绝不压倒大位置误差而选出不可达的坏解。
    """
    pen = 0.0
    # 抑制前臂自转 (J17/J31, idx=4) 与肩偏航 (J15/J29, idx=2) 超过 120° 的极端反拧
    for idx, limit_rad in ((4, 2.10), (2, 2.10)):
        over = abs(float(q[idx])) - limit_rad
        if over > 0.0:
            pen += 0.02 * over
    # 若已解出对侧臂分支，优先保持本侧与对侧镜像同分支（防止一只手正、一只手反拧 180°）
    if q_mirror_ref is not None:
        elbow_diff = abs(float(q[4] - q_mirror_ref[4]))
        if elbow_diff > 0.8:
            pen += 0.03 * (elbow_diff - 0.8)
    return pen


def plan_branch(arms: dict, sequence: list, seeds: int = 16, max_iter: int = 80,
                rng_seed: int = 7) -> dict:
    """16 起点整链分支规划（含生理防反拧 + 左右臂双向镜像同分支约束）。

    sequence：[{side: (position, rotation)}, ...]，一般为 [approach, pregrasp, grasp, lift]（基座系）。
    先求解左臂并抑制极端反拧分支，再将左臂解镜像作为右臂的首选种子与同分支参考；
    若右臂解明显更优，再反向镜像回左臂，杜绝单侧掉入局部极小或 180° 反拧。
    返回 {side: [(q, err_pos[m], err_rot[rad]), ...]}，顺序与 sequence 一致。
    """
    def _solve_side(side: str, mirror_chain: list[np.ndarray] | None) -> list:
        arm = arms[side]
        seed_list = arm.random_seeds(seeds, rng_seed)
        if mirror_chain is not None:
            seed_list = [mirror_chain[0]] + seed_list

        best, best_score = None, np.inf
        for seed in seed_list:
            q = np.clip(seed, arm.lo, arm.hi)
            chain, score = [], 0.0
            for k, targets in enumerate(sequence):
                q_ref = mirror_chain[k] if mirror_chain is not None else None
                q, ep, er = arm.solve(q, *targets[side], max_iter=max_iter)
                if q_ref is not None and (ep > 0.010 or er > 0.05):
                    q2, ep2, er2 = arm.solve(q_ref, *targets[side], max_iter=max_iter)
                    if ep2 + 0.2 * er2 < ep + 0.2 * er:
                        q, ep, er = q2, ep2, er2
                chain.append((q.copy(), ep, er))
                step_score = ep + 0.2 * er + _anti_twist_penalty(q, q_ref)
                score = max(score, step_score)
            if score < best_score:
                best, best_score = chain, score
        return best

    out = {}
    order = [s for s in ("L", "R") if s in arms] + [s for s in arms if s not in ("L", "R")]
    for side in order:
        mirror_chain = None
        if side == "R" and "L" in out:
            mirror_chain = [ARM_MIRROR_SIGNS * item[0] for item in out["L"]]
        out[side] = _solve_side(side, mirror_chain)

    # 双向对称兜底：若右臂整链精度明显优于左臂，用右臂镜像反哺左臂重解一次
    if "L" in out and "R" in out:
        worst_l = max(ep + 0.2 * er for _, ep, er in out["L"])
        worst_r = max(ep + 0.2 * er for _, ep, er in out["R"])
        if worst_r + 0.005 < worst_l:
            mirror_l = [ARM_MIRROR_SIGNS * item[0] for item in out["R"]]
            cand_l = _solve_side("L", mirror_l)
            if max(ep + 0.2 * er for _, ep, er in cand_l) < worst_l:
                out["L"] = cand_l
    return out


def chain_out_of_reach(chain: dict, labels: list, tol_pos: float, tol_rot: float) -> list:
    """分支闸门：返回超出阈值的 (阶段, 手, 位置残差 m, 姿态残差 rad)。位置与姿态**分别**判定。"""
    bad = []
    for idx, label in enumerate(labels):
        for side, items in chain.items():
            _, ep, er = items[idx]
            if ep > tol_pos or er > tol_rot:
                bad.append((label, side, ep, er))
    return bad
