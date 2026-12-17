"""纯 Python 离线自检脚本（零 Isaac 依赖，Windows / Linux 本地直接运行）。

模块职责：
  在不依赖 Isaac Sim / PyTorch / OpenCV 的纯 Python + NumPy + PyYAML 环境下，依次校验：
    1. 零 Isaac 依赖静态检查（core/ 与 eval/ 源码严禁 import isaacsim）；
    2. YAML 配置加载与派生几何量动态计算（table_3 几何、CrossBeamNear、FrameBeamFront/Back、4 个 36h11 标签）；
    3. table_leg 抓取位姿反推、右手 MIRROR_Y 镜像对称性、水平握拳朝向与防纵梁干涉检查；
    4. URDF 运动学 FK/IK 收敛、16 起点整链分支规划（APPROACH → PREGRASP → GRASP → LIFT）与物理限位余量；
    5. vision_pnp 4 码 16 角点几何与 PoseFilter（中值抗野值 + EMA/SLERP + 伸手前冻结锁姿）单元测试；
    6. base_adjust 判据分离 + 在线算高收敛到 0.680 m 单元测试；
    7. SafetyLogger 5 项防断指指标导出 + 众擎 ROS 2 JointCommand 50 DOF 打包协议单元测试。

运行命令：
  python -m t800_grasp.tests.test_offline
"""
from __future__ import annotations

import math
import tempfile
from pathlib import Path

import numpy as np

from ..adapters.engineai_ros2_env import (
    get_movable_joint_order,
    pack_engineai_joint_command_payload,
    pack_engineai_override_command_payload,
)
from ..core.base_adjust import (
    REACH_TOL_POS_M,
    REACH_TOL_ROT_RAD,
    compute_base_adjustment,
    compute_online_target_base_z,
    format_adjustment,
    is_pose_reachable,
)
from ..core.config_loader import (
    DEFAULT_URDF,
    PKG_ROOT,
    check_frame_beam_clearance,
    grasp_poses_in_world,
    load_grasp_modes,
    load_table_config,
    wrist_pose_in_table,
)
from ..core.kinematics_ik import (
    HAND_L,
    HAND_R,
    WRIST_JOINTS,
    ArmIK,
    URDFModel,
    chain_out_of_reach,
    plan_branch,
)
from ..core.transforms import inv_T, make_T, mirror_pose, rot_z
from ..core.vision_pnp import PoseFilter, TableDetector
from ..eval.safety_logger import SafetyLogger

HOME_POSTURE = {
    "J12_TORSO_YAW": 0.0,
    "J16_ELBOW_PITCH_L": -0.3,
    "J30_ELBOW_PITCH_R": -0.3,
    "J41_HEAD_PITCH": 0.36859,
    "J42_HEAD_YAW": 0.0,
}


def test_zero_isaac_dependency() -> None:
    """检查 1：使用 AST 解析校验 core/ 与 eval/ 严禁导入 isaacsim / omni / pxr。"""
    import ast
    forbidden = ("isaacsim", "omni", "pxr")
    for sub in ("core", "eval"):
        for py_file in (PKG_ROOT / sub).glob("*.py"):
            tree = ast.parse(py_file.read_text(encoding="utf-8"), filename=str(py_file))
            for node in ast.walk(tree):
                if isinstance(node, ast.Import):
                    for alias in node.names:
                        assert not alias.name.startswith(forbidden), f"{py_file} 违反零 Isaac 依赖红线：{alias.name}"
                elif isinstance(node, ast.ImportFrom):
                    mod = node.module or ""
                    assert not mod.startswith(forbidden), f"{py_file} 违反零 Isaac 依赖红线：{mod}"
    print("[PASS] 1. 零 Isaac 依赖 AST 静态检查（core/ 与 eval/ 均无 isaacsim/omni/pxr 导入）")


def test_yaml_and_derived_geometry() -> tuple[dict, dict]:
    """检查 2：YAML 原始量加载与派生几何量自动计算。"""
    tcfg = load_table_config()
    modes = load_grasp_modes(table_cfg=tcfg)

    t = tcfg["table"]
    assert math.isclose(t["bottom_z_m"], 0.78, abs_tol=1e-6)
    assert math.isclose(t["total_mass_kg"], 10.0, abs_tol=1e-6)
    assert np.allclose(t["crossbeam"]["near_x_range_m"], [-0.56, -0.54], atol=1e-6)
    assert math.isclose(t["crossbeam"]["bottom_z_m"], 0.74, abs_tol=1e-6)
    assert np.allclose(t["frame_beam"]["y_range_pos_m"], [0.235, 0.265], atol=1e-6)
    assert np.allclose(t["frame_beam"]["z_range_m"], [0.75, 0.78], atol=1e-6)

    assert tcfg["apriltag"]["dictionary"] == "DICT_APRILTAG_36h11"
    assert set(tcfg["apriltag"]["tags"].keys()) == {10, 11, 12, 13}
    assert set(modes.keys()) == {"table_leg"}
    assert modes["table_leg"]["lift_plan"] == "B"

    print(
        f"[PASS] 2. YAML 加载与派生几何校验 "
        f"(桌底={t['bottom_z_m']:.2f}m, CrossBeamNear底={t['crossbeam']['bottom_z_m']:.2f}m, "
        f"FrameBeam y={t['frame_beam']['y_range_pos_m']}, 4x36h11 ID=10..13)"
    )
    return tcfg, modes


def test_grasp_geometry_and_clearance(tcfg: dict, modes: dict) -> None:
    """检查 3：table_leg 水平握拳抓取位姿反推、右手镜像对称性与防纵梁干涉检查。"""
    T_table = make_T(np.eye(3), tcfg["scene"]["table_world_xyz_m"])
    mcfg = modes["table_leg"]
    T_w_L = wrist_pose_in_table(0.0, mcfg, tcfg)
    T_w_R = mirror_pose(T_w_L)
    assert math.isclose(float(np.linalg.det(T_w_L[:3, :3])), 1.0, abs_tol=1e-6)
    assert math.isclose(float(np.linalg.det(T_w_R[:3, :3])), 1.0, abs_tol=1e-6)
    assert math.isclose(T_w_L[1, 3], -T_w_R[1, 3], abs_tol=1e-6)
    assert math.isclose(T_w_L[0, 3], T_w_R[0, 3], abs_tol=1e-6)
    assert math.isclose(T_w_L[2, 3], T_w_R[2, 3], abs_tol=1e-6)

    poses_w = grasp_poses_in_world(T_table, mcfg, tcfg)
    assert set(poses_w.keys()) == {"APPROACH", "PREGRASP", "GRASP", "LIFT"}

    clr = check_frame_beam_clearance(mcfg, tcfg)
    assert clr["is_clear"], f"table_leg 与纵梁发生干涉：{clr}"
    wu = mcfg["derived"]["web_up_table"]
    pn = mcfg["derived"]["palm_normal_table"]
    assert wu[2] > 0.95, f"table_leg 虎口未水平朝上（pitch=12°）：{wu}"
    assert pn[1] < -0.95, f"table_leg 掌心未朝向桌腿内侧 -y：{pn}"
    print(
        f"[PASS] 3. table_leg 水平握拳几何与防纵梁干涉校验 "
        f"(anchor={np.round(clr['hook_table_m'], 3).tolist()}, "
        f"纵梁最小间隙={clr['min_clearance_mm']:.1f} mm, web_z=+{wu[2]:.2f}, palm_y={pn[1]:.2f})"
    )


def test_urdf_fk_ik_and_branch_planning(tcfg: dict, modes: dict) -> dict:
    """检查 4：URDF 正逆运动学收敛、16 起点整链规划与关节余量统计。"""
    urdf = URDFModel.load(DEFAULT_URDF)
    arms = {s: ArmIK(urdf, s, HOME_POSTURE) for s in ("L", "R")}

    # 4a) 单点 FK -> IK 往返精度自检
    for side in ("L", "R"):
        q_test = np.array([-0.35, 0.20 if side == "L" else -0.20, 0.10, -1.10, 0.30, 0.10, -0.15])
        T_gt = arms[side].fk(q_test)
        q_sol, ep, er = arms[side].solve(arms[side].q_nominal, T_gt[:3, 3], T_gt[:3, :3], max_iter=80)
        assert ep < 1e-3 and er < math.radians(0.5), f"{side} FK->IK 往返失败：ep={ep}, er={er}"
        assert np.all(q_sol >= arms[side].lo - 1e-9) and np.all(q_sol <= arms[side].hi + 1e-9)

    # 4b) 锁定最佳站位（base_x=-0.50, base_z=0.68 m）16 起点整链规划
    T_table = make_T(np.eye(3), tcfg["scene"]["table_world_xyz_m"])
    bx, by, bz_default = tcfg["scene"]["base_default_xyz_m"]
    labels = ["APPROACH", "PREGRASP", "GRASP", "LIFT"]
    mcfg = modes["table_leg"]
    poses_w = grasp_poses_in_world(T_table, mcfg, tcfg)
    T_base_world = inv_T(make_T(np.eye(3), [bx, by, bz_default]))
    seq_base = [
        {
            s: (
                (T_base_world @ make_T(poses_w[lb][s][1], poses_w[lb][s][0]))[:3, 3],
                (T_base_world @ make_T(poses_w[lb][s][1], poses_w[lb][s][0]))[:3, :3],
            )
            for s in ("L", "R")
        }
        for lb in labels
    ]
    ch = plan_branch(arms, seq_base, seeds=16, max_iter=80)
    tol_pos = float(mcfg["reach_tol_pos_m"])
    tol_rot = math.radians(float(mcfg["reach_tol_rot_deg"]))
    bad = chain_out_of_reach(ch, labels, tol_pos, tol_rot)

    worst_pos_mm = max(ch[s][i][1] for s in ("L", "R") for i in range(4)) * 1000.0
    worst_rot_deg = math.degrees(max(ch[s][i][2] for s in ("L", "R") for i in range(4)))
    min_margin_deg = math.degrees(
        min(float(arms[s].joint_margins(ch[s][i][0]).min()) for s in ("L", "R") for i in range(4))
    )
    assert len(bad) == 0, f"table_leg@{bz_default}m 整链规划超阈值：{bad}"
    assert min_margin_deg >= math.degrees(0.05) - 0.1, f"table_leg 关节余量不足：{min_margin_deg:.2f}°"

    print(
        f"[PASS] 4. URDF 16起点整链IK table_leg@{bz_default:.2f}m | "
        f"最坏残差={worst_pos_mm:.2f} mm / {worst_rot_deg:.2f} deg | "
        f"最小关节物理余量={min_margin_deg:.2f} deg"
    )
    return {
        "worst_pos_mm": round(worst_pos_mm, 3),
        "worst_rot_deg": round(worst_rot_deg, 3),
        "min_joint_margin_deg": round(min_margin_deg, 2),
    }


def test_vision_corners_and_pose_filter(tcfg: dict) -> None:
    """检查 5：4 码 16 角点几何与 PoseFilter 中值抗野值 + 冻结锁姿。"""
    det = TableDetector(tcfg)
    assert len(det.object_points) == 4
    total_corners = sum(pts.shape[0] for pts in det.object_points.values())
    assert total_corners == 16
    for tid, pts in det.object_points.items():
        assert np.allclose(pts[:, 2], 0.8005, atol=1e-6)
        side_len = float(np.linalg.norm(pts[1] - pts[0]))
        assert math.isclose(side_len, 0.10, abs_tol=1e-6), f"tag {tid} 边长错误：{side_len}"

    pf = PoseFilter(window_size=5, ema_alpha=0.5, min_samples=3)
    T_true = make_T(rot_z(0.05), [0.45, 0.0, 0.0])
    rng = np.random.default_rng(1)
    for i in range(5):
        noise_p = rng.normal(0.0, 0.001, 3)
        if i == 2:
            noise_p = np.array([0.15, -0.10, 0.08])
        T_obs = make_T(rot_z(0.05 + (0.2 if i == 2 else 0.001)), T_true[:3, 3] + noise_p)
        T_est, _ = pf.update(T_obs)
    err_mm = float(np.linalg.norm(T_est[:3, 3] - T_true[:3, 3])) * 1000.0
    assert err_mm < 5.0, f"PoseFilter 抗野值失败：误差 {err_mm:.2f} mm"

    T_locked = pf.freeze()
    assert pf.is_frozen
    T_after, _ = pf.update(make_T(rot_z(1.2), [2.0, 2.0, 1.0]))
    assert np.allclose(T_after, T_locked, atol=1e-12)
    print(f"[PASS] 5. 视觉 4码16角点与 PoseFilter 抗野值/冻结锁姿校验 (野值150mm下滤波误差={err_mm:.2f} mm)")


def test_base_adjust_and_online_height(tcfg: dict, modes: dict) -> None:
    """检查 6：base_adjust 判据分离 + 任意初始站高在线收敛到同一 target_base_z = 0.680 m。"""
    assert not is_pose_reachable(0.015, math.radians(0.5), REACH_TOL_POS_M, REACH_TOL_ROT_RAD)
    assert not is_pose_reachable(0.005, math.radians(4.0), REACH_TOL_POS_M, REACH_TOL_ROT_RAD)
    assert is_pose_reachable(0.008, math.radians(2.5), REACH_TOL_POS_M, REACH_TOL_ROT_RAD)

    T_table = make_T(np.eye(3), tcfg["scene"]["table_world_xyz_m"])
    bx, by, _ = tcfg["scene"]["base_default_xyz_m"]
    targets = []
    for z_init in (0.68, 0.95, 1.00):
        T_base = make_T(np.eye(3), [bx, by, z_init])
        T_base_table = inv_T(T_base) @ T_table
        info = compute_online_target_base_z(z_init, T_base_table, modes["table_leg"], tcfg, T_world_base=T_base)
        assert info["online_computed"] is True
        targets.append(info["target_base_z_m"])
    expected_z = float(modes["table_leg"]["derived"]["hook_table_m"][2]) + float(
        modes["table_leg"].get("optimal_base_minus_grasp_z_m", -0.005)
    )
    assert max(targets) - min(targets) < 1e-6, f"不同初始高度收敛不一致：{targets}"
    assert math.isclose(targets[0], expected_z, abs_tol=1e-3), f"预期 {expected_z:.3f} m，实际 {targets[0]}"

    urdf = URDFModel.load(DEFAULT_URDF)
    arms = {s: ArmIK(urdf, s, HOME_POSTURE) for s in ("L", "R")}
    T_base_opt = make_T(np.eye(3), tcfg["scene"]["base_default_xyz_m"])
    adj = compute_base_adjustment(arms, T_table, T_base_opt, modes["table_leg"], tcfg, seeds=8, min_safe_z=0.66)
    assert adj["reachable"] is True
    print(f"[PASS] 6. base_adjust 与在线算高校验 (0.68/0.95/1.00m -> target_base_z={targets[0]:.3f} m | {format_adjustment(adj)})")


def test_safety_logger_and_engineai_pack() -> None:
    """检查 7：SafetyLogger 5 项防断指指标导出 + 众擎 50 DOF JointCommand 打包协议校验。"""
    with tempfile.TemporaryDirectory() as tmp:
        tmp_dir = Path(tmp)
        logger = SafetyLogger(mode="table_leg", hook_fingers=("THUMB", "INDEX", "MIDDLE"))
        for i in range(140):
            t = i * 0.1
            state = "LIFT" if i < 20 else "HOLD"
            f_torq = {j: 0.45 for j in HAND_L + HAND_R}
            f_torq["J23_INDEX_BASE_L"] = 0.95
            w_torq = {j: 2.4 for j in WRIST_JOINTS}
            w_torq["J18_WRIST_PITCH_L"] = 4.5
            contacts = {
                s: {
                    "THUMB": (8.0, 1.0),
                    "INDEX": (10.0, 1.2),
                    "MIDDLE": (9.5, 1.1),
                    "PALM": (0.0, 0.0),
                }
                for s in ("L", "R")
            }
            rise = 0.04 * min(1.0, i / 20.0)
            drift = 0.001 * ((i - 20) / 120.0) if i >= 20 else 0.0
            T_tab = make_T(np.eye(3), [0.45 + drift, 0.0, rise])
            logger.record(t, state, f_torq, w_torq, contacts, T_tab, 0.72)
        out_json = logger.export_json(tmp_dir)
        assert out_json.exists()
        summary = logger.summarize()
        assert summary["active_work_within_limits"] is True

    joint_order = ["J00_HIP_PITCH_L", "J03_KNEE_PITCH_L", "J13_SHOULDER_PITCH_L", "J18_WRIST_PITCH_L", "J23_INDEX_BASE_L"]
    payload = pack_engineai_joint_command_payload(
        joint_order=joint_order,
        targets_rad={"J03_KNEE_PITCH_L": math.radians(-15.0), "J13_SHOULDER_PITCH_L": 0.4, "J23_INDEX_BASE_L": -0.8},
        seq=7,
    )
    assert payload["seq"] == 7 and len(payload["position"]) == 5
    assert len(payload["torque"]) == 5 and len(payload["feed_forward_torque"]) == 5
    # 外层下肢硬限位：膝关节严禁反屈（-15° 自动裁剪至 ≥ 0°），且增益对齐官方 t800pro/pd_joint_test.yaml
    assert payload["position"][1] >= 0.0 - 1e-9
    assert payload["stiffness"][2] == 120.0 and payload["stiffness"][4] == 20.0
    assert math.isclose(payload["damping"][4], 0.30, abs_tol=1e-6)

    # 校验 43-DoF 可动关节索引严格对齐真机 J00..J42（过滤 fixed 关节，防止索引偏移 +2）
    urdf = URDFModel.load(DEFAULT_URDF)
    movable = get_movable_joint_order(urdf)
    assert len(movable) == 43, f"T800 Pro 可动关节数应为 43，实际 {len(movable)}"
    assert movable[0] == "J00_HIP_PITCH_L" and movable[12] == "J12_TORSO_YAW" and movable[42] == "J42_HEAD_YAW"

    # 校验纯上肢覆盖指令（JointOverrideCommand）绝不包含下肢 0..11 且支持 gain_scale
    ov = pack_engineai_override_command_payload(
        joint_order=movable,
        targets_rad={"J03_KNEE_PITCH_L": 0.5, "J12_TORSO_YAW": 0.05, "J13_SHOULDER_PITCH_L": 0.4, "J23_INDEX_BASE_L": -0.8},
        seq=9,
        gain_scale=0.5,
    )
    assert ov["seq"] == 9 and ov["mode"] == "override" and math.isclose(ov["weight"], 1.0, abs_tol=1e-6)
    assert len(ov["torque"]) == len(ov["joint_indices"])
    assert ov["joint_indices"] == [12, 13, 23], f"上肢索引错位或混入下肢：{ov['joint_indices']}"
    assert all(i >= 12 for i in ov["joint_indices"])
    assert math.isclose(ov["stiffness"][1], 60.0, abs_tol=1e-6)  # 120 * 0.5
    assert math.isclose(ov["stiffness"][2], 10.0, abs_tol=1e-6)  # 20 * 0.5 (官方 t800pro 手指 kp=20)

    # 校验“垫高桌子 +0.30m + 站立 0.98m 不下蹲”场景下 16 起点上肢 IK 100% 可达
    tcfg = load_table_config()
    modes = load_grasp_modes(table_cfg=tcfg)
    arms = {s: ArmIK(urdf, s, HOME_POSTURE) for s in ("L", "R")}
    tx, ty, tz = tcfg["scene"]["table_world_xyz_m"]
    T_table_elev = make_T(np.eye(3), [tx, ty, tz + 0.30])
    T_base_stand = make_T(np.eye(3), [-0.50, 0.0, 0.98])
    poses_w = grasp_poses_in_world(T_table_elev, modes["table_leg"], tcfg)
    labels = ["APPROACH", "PREGRASP", "GRASP", "LIFT"]
    T_b_w = inv_T(T_base_stand)
    seq_base = [
        {
            s: (
                (T_b_w @ make_T(poses_w[lb][s][1], poses_w[lb][s][0]))[:3, 3],
                (T_b_w @ make_T(poses_w[lb][s][1], poses_w[lb][s][0]))[:3, :3],
            )
            for s in ("L", "R")
        }
        for lb in labels
    ]
    ch_elev = plan_branch(arms, seq_base, seeds=16, max_iter=80)
    bad_elev = chain_out_of_reach(ch_elev, labels, float(modes["table_leg"]["reach_tol_pos_m"]), math.radians(float(modes["table_leg"]["reach_tol_rot_deg"])))
    assert len(bad_elev) == 0, f"垫高桌子+0.30m 站立 0.98m 不可达：{bad_elev}"

    print("[PASS] 7. SafetyLogger、43-DoF JointCommand/JointOverrideCommand 打包与垫高桌子站立可达校验")


def main() -> None:
    print("=" * 72)
    print("T800 Pro 上肢抓取包 t800_grasp 离线自检（零 Isaac 依赖）")
    print("=" * 72)
    test_zero_isaac_dependency()
    tcfg, modes = test_yaml_and_derived_geometry()
    test_grasp_geometry_and_clearance(tcfg, modes)
    test_urdf_fk_ik_and_branch_planning(tcfg, modes)
    test_vision_corners_and_pose_filter(tcfg)
    test_base_adjust_and_online_height(tcfg, modes)
    test_safety_logger_and_engineai_pack()
    print("=" * 72)
    print("ALL OFFLINE SELF-TESTS PASSED!")
    print("=" * 72)


if __name__ == "__main__":
    main()
