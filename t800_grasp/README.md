# `t800_grasp` —— T800 Pro 上肢双臂抓取 Sim2Sim 框架（MuJoCo → Isaac Sim）

> **核心前提与硬性红线（全周期必须严格遵守）**：
> 1. **绝不损毁众擎 T800 Pro 机器人本体**：一切关节角度与力矩控制必须严格基于官方 URDF（`t800pro_43dof/urdf/serial_t800pro.urdf`），手指力矩上限 **`1.1 N·m`**、手腕力矩上限 **`5.0 N·m`**，IK 求解向内收缩 `0.05 rad` 安全余量；
> 2. **必须符合人类正常自然动作**：双手左右对称（虎口正对桌腿包握、承重优先落在手腕与虎口而非脆弱指尖），**绝对禁止前臂/手腕 180° 反拧或左右手不对称姿势**；
> 3. **必须现实物理世界可达到、可落地**：不作弊、不穿模；下肢复用同事提供的蹲起策略函数（`model_5741.pt`，稳定带 `base_z ≥ 0.86 m`），先稳妥做好视觉识别与上肢抓取；
> 4. **完整记录可追溯**：每次新增代码、修改构型或解决重大问题，必须同步更新 [工作进度.md](./工作进度.md) 与 [开发记录.md](./开发记录.md)；
> 5. **推送与拉取需经授权**：未经用户明确确认，严禁自动 `git push` 或从云端拉取覆盖本地文件（拉回本地 `E:\t800_grasp\` 的视频与日志必须带时间戳防覆盖）。
>
> **职责边界**：仅负责上肢双臂（14 DoF）+ 三指灵巧手（14 DoF）的视觉感知、位姿规划、URDF 运动学 IK、触觉力闭环与防断指安全审计。不写下肢步态、上肢不引入 MPC、不转向 VLA/ACT；**零污染**同事交付包原始文件。

---

## 1. 完整目录树

```text
t800_grasp/
├── __init__.py                  # 包声明
├── run_grasp.py                 # 主运行入口（Isaac Sim 6.0.1，支持 crossbeam / table_leg 与 ik / policy）
├── README.md                    # 本说明文档（目录树、文件职责与 IO、ROS 2 解耦架构）
├── launch.md                    # 常用直接 Python 启动命令清单与旧版参考资料地址
├── 工作进度.md                  # 四档状态看板（已完成 / 正在做 / 待办 / 暂不考虑）
├── 开发记录.md                  # 五段式技术开发与实测记录
├── configs/                     # 参数配置层（只存原始量，派生量由代码自动计算）
│   ├── table_params.yaml        # table_3 几何尺寸、4×36h11 标签、相机内参、手部几何、安全限值
│   └── grasp_modes.yaml         # crossbeam 与 table_leg 双抓取模式原始标定参数
├── core/                        # 纯 Python 核心算法层（零 Isaac 依赖，严禁 import isaacsim）
│   ├── __init__.py
│   ├── transforms.py            # 刚体变换工具（SE(3) / 四元数 / 旋转向量 / SLERP / MIRROR_Y）
│   ├── config_loader.py         # YAML 加载、派生几何动态计算、wrist_pose_in_table()、防纵梁干涉检查
│   ├── vision_pnp.py            # 鱼眼去畸变 + 4 码 16 角点 SQPNP/LM + 多帧中值/EMA 滤波 + 冻结锁姿
│   ├── kinematics_ik.py         # 纯 NumPy URDF 运动学 FK/Jacobian + DLS IK + 16 起点整链分支规划
│   ├── base_adjust.py           # 下肢协同调整（位置 10 mm / 姿态 3° 分离判据 + 0.86 m 安全下限）
│   └── grasp_fsm.py             # 统一抓取状态机（感知 → 调高 → 锁姿 → 规划 → 锁臂闭合 → 抬升 → 10-20s 保持）
├── adapters/                    # Isaac Sim 薄封装层（迁移 ROS 2 时仅替换本目录）
│   ├── __init__.py
│   ├── lower_body_bridge.py     # 外层复用同事蹲起策略 / IK 腿，暴露异步下肢接口
│   └── isaac_env.py             # Isaac 场景加载、USD 相机光学系翻转、独立关节下发、接触力与力矩读取
├── eval/                        # 防断指安全审计与双方案对比
│   ├── __init__.py
│   ├── safety_logger.py         # 全程采样并导出 outputs/<mode>_metrics.json（5 项防断指量化证据）
│   └── compare.py               # 自动读取双方案 JSON，终端打印并生成 outputs/comparison_report.md
├── tests/                       # 纯 Python 离线自检
│   ├── __init__.py
│   └── test_offline.py          # 零 Isaac 依赖离线自检（YAML / 几何干涉 / URDF IK / 视觉滤波 / base_adjust / 审计）
└── outputs/                     # 运行输出目录（<mode>_metrics.json、comparison_report.md）
```

---

## 2. 各文件职责与输入 / 输出说明

### 2.1 `configs/` 参数配置层

| 文件 | 核心职责 | 输入 / 依赖 | 输出 / 被谁读取 |
| --- | --- | --- | --- |
| `configs/table_params.yaml` | 存放 `table_3` 原始几何（1.20×0.60×0.80 m、横梁 `CrossBeamNear`、新增纵梁 `FrameBeamFront/Back`）、4 个 `36h11`（ID 10–13）标签 3D 位姿、Odin2 左目鱼眼内参、手部几何与安全限值。所有换桌项均标明 `【换桌子只需修改此处】` | 人工标定 / `table_3.usda` / `tag_layout.json` | 被 `core/config_loader.py` 读取并计算派生量 |
| `configs/grasp_modes.yaml` | 统一字段配置 `crossbeam`（扣抓横梁）与 `corner`（掌心托抱桌角）两套模式的原始抓取角、锚点偏移、手指开闭角、100 Hz 触觉闭环参数与安全闸门 | 人工标定 / RTX 服务器实跑微调 | 被 `core/config_loader.py` 读取并生成 `derived` 字典 |

### 2.2 `core/` 零 Isaac 依赖核心算法层

| 文件 | 核心职责 | 输入 | 输出 |
| --- | --- | --- | --- |
| `core/transforms.py` | 旋转矩阵、四元数（wxyz）、旋转向量、SLERP、余弦缓入缓出系数与左右手镜像矩阵 `MIRROR_Y` | 角度 / 3×3 / 4×4 NumPy 数组 | 标准化刚体变换矩阵与姿态误差（rad） |
| `core/config_loader.py` | 加载两份 YAML 并动态计算所有派生几何量；反推左手腕部目标位姿 `wrist_pose_in_table()`、生成左右手四阶段世界位姿 `grasp_poses_in_world()`；校验新增纵梁防干涉间隙 | YAML 路径、`T_world_table` | `table_cfg`、`modes` 字典、`{APPROACH,PREGRASP,GRASP,LIFT}` 位姿字典、纵梁间隙报告 |
| `core/vision_pnp.py` | 4 码 16 角点 3D 坐标生成、鱼眼去畸变 + ArUco 亚像素检测 + `SOLVEPNP_SQPNP` + `solvePnPRefineLM`；`PoseFilter` 实现滑窗中值抗野值 + EMA/SLERP 平滑 + 伸手前 `freeze()` 冻结锁姿 | BGR 图像（640×544）、`table_cfg`、逐帧 `T_world_table` | `T_cam_table` (4×4)、滤波后锁定 `T_world_table`、`FilterStats` |
| `core/kinematics_ik.py` | 纯 NumPy 解析 `serial_t800pro.urdf` 计算 FK 与预烘焙几何雅可比；DLS IK（λ=1e-4、0.05 rad 限位内收、零空间参考姿态项）；`plan_branch()` 16 起点整链分支规划 | `serial_t800pro.urdf`、目标 `(p, R)` 序列 | 各阶段关节角 `q` (rad)、位置/姿态残差、物理限位余量 |
| `core/base_adjust.py` | 评估 PREGRASP/GRASP/LIFT × L/R 共 6 个目标的工作空间可达性；**位置(10 mm)与姿态(3°)分别判定**；施加下肢安全高度下限 `min_safe_z = 0.86 m` | `arms`、`T_world_table`、`T_world_base`、模式与桌子配置 | 标准字典 `{dx, dy, dz, dyaw, need_adjust, residual_m, residual_now_m, dz_vision_m}` 及扩展审计字段 |
| `core/grasp_fsm.py` | 统一抓取状态机：串联等待、感知、下肢调高、复测锁姿、16 起点规划闸门、余弦插值、抓前扰动闸门、锁臂闭合、100 Hz 触觉闭环、方案 B/A 抬升与 10–20 s 保持期监控 | 抽象 `env`、`lower_bridge`、`urdf`、配置、`FSMConfig` | 执行结果字典 + 自动导出 `outputs/<mode>_metrics.json` |

### 2.3 `adapters/` Isaac Sim 薄封装层

| 文件 | 核心职责 | 输入 | 输出 |
| --- | --- | --- | --- |
| `adapters/lower_body_bridge.py` | 导入复用同事的 `grasp_teleop_table3_policy.py` 与 `keyboard_grasp_teleop.py`，同时支持 `--leg-mode ik` 与 `--leg-mode policy`（含 `pi/180` 增益单位换算与 armature）；向上肢暴露 `request_base_adjust()` 与 `get_lower_body_status()` | `stage`、`art`、`leg_mode`、异步高度请求 `dz` | 腿关节 USD 目标、`{base_z, is_reached, is_stable, fault}` 状态字典 |
| `adapters/isaac_env.py` | 启动 Isaac Sim 6.0.1 并加载场景；200 Hz 物理 / 100 Hz 控制步进；头部相机取图与 `T_base_cam`（显式 USD 行向量转置 + `-Z/+Y → +Z/-Y` 光学系翻转）；**关闭自动镜像**独立下发左右臂/手目标（deg）；读取 6 指尖 + 掌心三维接触力与手指/手腕实时力矩 | 上肢关节目标（rad）、场景配置 | 相机图像、刚体世界位姿、接触力 `(fn, ft)`、关节力矩（N·m） |

### 2.4 `eval/`、`tests/` 与主入口

| 文件 | 核心职责 | 输入 | 输出 |
| --- | --- | --- | --- |
| `eval/safety_logger.py` | 100 Hz 全程记录手指 14 关节力矩（上限 1.1 N·m）、手腕 4 关节力矩（上限 5.0 N·m）、接触力法向/剪切分解、起抬冲击峰值与 10–20 s 保持期最小力/衰减率/漂移/打滑判定 | 每步力矩、接触力、桌体位姿、基座高度 | `outputs/<mode>_metrics.json` |
| `eval/compare.py` | 独立 CLI 脚本，对比 `crossbeam_metrics.json` 与 `corner_metrics.json` | `outputs/` 下两份 JSON | 终端并排表格 + `outputs/comparison_report.md` |
| `run_grasp.py` | Isaac Sim 主入口，解析 `--mode / --leg-mode / --squat-height / --hold-seconds / --headless` 等参数并驱动 `GraspFSM` | 命令行参数、YAML、URDF | 运行日志 + `outputs/<mode>_metrics.json` |
| `tests/test_offline.py` | 纯 Python 离线自检（AST 零依赖检查、YAML 派生量、防纵梁干涉、URDF 16 起点 IK、视觉滤波锁姿、`base_adjust` 判据分离、安全审计与对比报告） | 无（纯本地离线） | 终端 `[PASS]` 清单与量化指标 |

---

## 3. 架构解耦说明（如何无缝迁移至 ROS 2 真机）

本包严格采用 **「配置（`configs/`）+ 纯算法（`core/` + `eval/`）+ 环境薄封装（`adapters/`）」** 三层解耦架构：

1. **核心算法零污染**：`core/` 与 `eval/` 全部基于纯 Python + NumPy（及可选 OpenCV），通过 AST 自检强制禁止导入 `isaacsim` / `omni` / `pxr`。
2. **真机迁移只需替换 `adapters/`**：
   - 将 `adapters/isaac_env.py` 替换为 `adapters/ros2_env.py`：
     - `get_head_camera_image()` ← 订阅头部相机 `sensor_msgs/Image`；
     - `get_camera_pose_in_base()` ← `tf2` 查询 `lookupTransform("base_link", "camera_optical")`；
     - `set_upper_body_targets_rad()` → 发布左右臂/三指手控制 Topic（按真机单位约定）；
     - `get_contact_forces()` / `get_*_torques_nm()` ← 订阅灵巧手 6 通道 485 触觉与关节状态 `sensor_msgs/JointState`。
   - 将 `adapters/lower_body_bridge.py` 替换为 `adapters/ros2_lower_bridge.py`：
     - `request_base_adjust(dz, dx, dy, dyaw)` → 发布下肢协同调整 Topic / 调用 Service；
     - `get_lower_body_status()` ← 订阅下肢反馈的当前高度与站稳确认信号。
3. **双机协同复用**：所有位姿与规划均定义在机器人各自基座系与桌子系，配合 ROS 2 命名空间（`/robot1`、`/robot2`）与 `MIRROR_Y` 镜像机制，第二台机器人直接复用同一套 `configs/` 与 `core/`。

---

## 4. 双方案设计对比（`crossbeam` vs `corner`）

| 维度 | `crossbeam`（扣抓横梁） | `corner`（掌心托抱桌角） |
| --- | --- | --- |
| 承重机理 | 食指 + 中指远节水平扣住近端横梁底面（z=0.74 m），拇指抵端面辅助；加压时指尖反向补偿 `squeeze_tip_factor = -1.0` | 掌心/虎口从桌角外下方倾斜托抱（`yaw=+15°, tilt=15°, cradle_roll=20°`），手掌承重为主、三指轻扣防滑 |
| 防纵梁干涉 | 锚点 `y = 0.16 m`，距新增纵梁 `FrameBeamFront`（`y ∈ [0.235, 0.265]`）内侧间隙 ≥ 75 mm | 锚点自动取纵梁外侧面 + 20 mm（`y = 0.285 m`），完全位于纵梁外侧无干涉 |
| 下肢高度适配 | MuJoCo 标定舒适高度为 `0.82 m`（低于策略 `≥ 0.86 m` 稳定带，需在服务器重点验证 0.86 m 可达性与站位微调） | **原生适配 `base_z = 0.90 m` 稳定带**，无需深蹲压迫踝关节 |
| 防断指风险点 | 全部重力由食指/中指 1.1 N·m 伺服承担，起抬冲击与长时间保持需重点审计力矩占用率 | 掌心法向分担主要垂直载荷，预期大幅降低手指关节力矩占用率与侧向别劲 |
| 决策依据 | 在 RTX 服务器上分别运行两种方案（`--hold-seconds 12`），运行 `python -m t800_grasp.eval.compare` 以量化对比报告为准 | 同左 |
