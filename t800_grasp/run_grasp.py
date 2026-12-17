#!/usr/bin/env python3
"""T800 Pro 上肢双臂抓取主运行入口（Isaac Sim 6.0.1）。

模块职责：
  解析命令行参数，加载 YAML 配置与 URDF 运动学模型，组装 `IsaacGraspEnv`、
  `LowerBodyBridge` 与 `GraspFSM`，执行完整的双臂抓取与 10–20 s 保持期安全审计，
  最终自动导出 `t800_grasp/outputs/<mode>_metrics.json`。

直接 Python 命令行启动示例（云服务器）：
  OMNI_KIT_ACCEPT_EULA=YES /root/venvs/isaacsim/bin/python -m t800_grasp.run_grasp \
      --mode table_leg --leg-mode ik --init-stand-z 1.00 --hold-seconds 12 --headless
"""
from __future__ import annotations

import argparse
from pathlib import Path

from .core.config_loader import (
    DEFAULT_MODES_YAML,
    DEFAULT_TABLE_YAML,
    DEFAULT_URDF,
    PKG_ROOT,
    load_grasp_modes,
    load_table_config,
)
from .core.grasp_fsm import FSMConfig, GraspFSM
from .core.kinematics_ik import URDFModel

# 零空间参考姿态（来自 MuJoCo 验证通过的 poses.json，双肘微弯 -0.3 rad，头俯仰 0.3686 rad）
DEFAULT_HOME_POSTURE = {
    "J12_TORSO_YAW": 0.0,
    "J16_ELBOW_PITCH_L": -0.3,
    "J30_ELBOW_PITCH_R": -0.3,
    "J41_HEAD_PITCH": 0.36859,
    "J42_HEAD_YAW": 0.0,
}


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="T800 Pro 双臂视觉抓取主入口（table_leg 水平包握桌腿）")
    parser.add_argument("--mode", choices=("table_leg",), default="table_leg",
                        help="抓取构型：table_leg（虎口包握近端桌腿）")
    parser.add_argument("--backend", choices=("isaac", "engineai_ros2"), default="isaac",
                        help="运行后端：isaac（Isaac Sim 仿真）或 engineai_ros2（众擎官方 ROS 2 JointCommand 真机接口）")
    parser.add_argument("--leg-mode", choices=("ik", "policy"), default="ik",
                        help="下肢模式：ik（固定骨盆+运动学下蹲）或 policy（动态下肢策略）")
    parser.add_argument("--init-stand-z", type=float, default=None,
                        help="初始站立骨盆高度（m，默认读取 table_params.yaml 锁定最佳站高 0.68 m，可手动指定 0.95/1.00 等测试收敛）")
    parser.add_argument("--verify-frames-dir", default=str(PKG_ROOT / "outputs" / "verify_frames"),
                        help="5 张核查截图输出目录")
    parser.add_argument("--base-x", type=float, default=None, help="覆盖初始基座 X（m）")
    parser.add_argument("--base-y", type=float, default=None, help="覆盖初始基座 Y（m）")
    parser.add_argument("--hold-seconds", type=float, default=12.0,
                        help="起抬后保持期监控时长（s，推荐 10–20 s）")
    parser.add_argument("--speed", type=float, default=1.0,
                        help="上肢动作速度倍率（如 0.3 为 0.3 倍慢动作便于观察）")
    parser.add_argument("--headless", action="store_true", help="无界面模式运行")
    parser.add_argument("--upper-body-only", action="store_true",
                        help="纯上肢调试模式：跳过下肢下蹲、不发下肢指令（真机配合众擎 lower_body_balance 站立平衡，默认只抓稳不抬）")
    parser.add_argument("--lift-plan", choices=("none", "A", "B"), default=None,
                        help="抬升方式：none=只抓稳保持不抬（--upper-body-only 默认），A=纯上肢微抬（下肢不动），B=锁双臂+下肢起身（全身默认）")
    parser.add_argument("--dry-run", action="store_true",
                        help="无桌空跑安全校验模式：执行视觉+在线IK+慢速伸手到 GRASP 预览后停止，不夹紧不抬桌")
    parser.add_argument("--real-time", action="store_true",
                        help="仅 --backend engineai_ros2 有效：切为真机 100 Hz 挂钟实时模式（默认 sim_sync 逐拍握手）")
    parser.add_argument("--cmd-mode", choices=("auto", "override", "joint_command"), default="auto",
                        help="仅 --backend engineai_ros2 有效：auto（纯上肢自动走 /motion/joint_override_command，全身走 /hardware/joint_command）")
    parser.add_argument("--gain-scale", type=float, default=1.0,
                        help="仅 --backend engineai_ros2 有效：上肢刚度/阻尼缩放（首次真机测试推荐 0.5）")
    parser.add_argument("--camera-topic", default="/camera/left/image_raw",
                        help="仅 --backend engineai_ros2 有效：头部相机 RGB 话题名（如 /camera/cam_head/color/image_raw）")
    parser.add_argument("--camera-info-topic", default="/camera/left/camera_info",
                        help="仅 --backend engineai_ros2 有效：头部相机内参话题名")
    parser.add_argument("--override-topic", default="/motion/joint_override_command",
                        help="仅 --backend engineai_ros2 有效：上肢覆盖控制话题名")
    parser.add_argument("--use-yaml-camera-info", action="store_true",
                        help="仅 --backend engineai_ros2 有效：不等待 camera_info 话题，直接使用 table_params.yaml 内参")
    parser.add_argument("--table-elevate-m", type=float, default=0.0,
                        help="仅 --backend isaac 有效：运行时把仿真桌子整体垫高 N 米（如 0.30 模拟真机垫高桌子，零修改原 USD）")
    parser.add_argument("--table-yaml", default=str(DEFAULT_TABLE_YAML), help="桌子与标签配置文件路径")
    parser.add_argument("--modes-yaml", default=str(DEFAULT_MODES_YAML), help="抓取模式配置文件路径")
    parser.add_argument("--output-dir", default=str(PKG_ROOT / "outputs"), help="安全审计 JSON 输出目录")
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    table_cfg = load_table_config(args.table_yaml)
    modes = load_grasp_modes(args.modes_yaml, table_cfg)
    mode_cfg = modes[args.mode]
    urdf = URDFModel.load(DEFAULT_URDF)

    default_xyz = table_cfg["scene"]["base_default_xyz_m"]
    base_xy = (
        float(args.base_x) if args.base_x is not None else float(default_xyz[0]),
        float(args.base_y) if args.base_y is not None else float(default_xyz[1]),
    )

    init_z = float(args.init_stand_z) if args.init_stand_z is not None else (
        1.00 if (args.upper_body_only and args.real_time) else float(default_xyz[2])
    )
    if args.backend == "engineai_ros2":
        from .adapters.engineai_ros2_env import EngineAIRos2Env
        env = EngineAIRos2Env(
            table_cfg=table_cfg,
            urdf=urdf,
            fixed_lower_z=init_z,
            sim_sync=(not args.real_time),
            upper_body_only=args.upper_body_only,
            cmd_mode=args.cmd_mode,
            gain_scale=args.gain_scale,
            camera_topic=args.camera_topic,
            camera_info_topic=args.camera_info_topic,
            override_topic=args.override_topic,
            use_yaml_camera_info=args.use_yaml_camera_info,
        )
    else:
        # 延迟导入 Isaac 适配层，保持本文件静态检查时不强绑定 isaacsim
        from .adapters.isaac_env import IsaacGraspEnv
        env = IsaacGraspEnv(
            table_cfg=table_cfg,
            urdf=urdf,
            leg_mode=args.leg_mode,
            base_xy=base_xy,
            squat_height=init_z,
            table_elevate_m=args.table_elevate_m,
            headless=args.headless,
        )
    try:
        fsm_cfg = FSMConfig(
            mode=args.mode,
            lift_plan=args.lift_plan,
            upper_body_only=args.upper_body_only,
            dry_run=args.dry_run,
            hold_seconds=args.hold_seconds,
            speed=args.speed,
            output_dir=Path(args.output_dir),
            verify_frames_dir=Path(args.verify_frames_dir) if args.verify_frames_dir else None,
        )
        fsm = GraspFSM(
            env=env,
            lower_bridge=env.lower_bridge,
            urdf=urdf,
            table_cfg=table_cfg,
            mode_cfg=mode_cfg,
            home_posture=DEFAULT_HOME_POSTURE,
            fsm_cfg=fsm_cfg,
        )
        result = fsm.run()
        s = result["summary"]
        print("=" * 72)
        print(f"[RESULT] mode={args.mode} leg_mode={args.leg_mode} success={result['success']} reason={result['reason']}")
        print(f"[RESULT] verdict={s['safety_verdict']} finger_peak={s['finger_torque']['peak_nm']:.3f}Nm "
              f"({s['finger_torque']['peak_utilization_pct']:.1f}%) "
              f"wrist_peak={s['wrist_torque']['peak_nm']:.3f}Nm "
              f"({s['wrist_torque']['peak_utilization_pct']:.1f}%)")
        print(f"[RESULT] hold={s['hold_audit']['hold_duration_s']:.1f}s "
              f"min_force={s['hold_audit']['min_load_force_n']:.2f}N "
              f"drift={s['hold_audit']['table_drift_mm']:.2f}mm slipped={s['hold_audit']['slipped']}")
        print(f"[RESULT] metrics saved to: {result['metrics_path']}")
        print("=" * 72)
        if args.backend == "isaac" and not args.headless:
            print("[INFO] 实验结束，GUI 画面保持常驻（可自由旋转视角/查看关节，手动关闭窗口或按 Ctrl+C 退出）...", flush=True)
            while env.app.is_running():
                env.world.render()
    except Exception:
        import traceback
        traceback.print_exc()
        raise
    finally:
        env.close()


if __name__ == "__main__":
    main()
