# T800 Pro table_3 抓取场景 交接文档

> 目的：在已验证的蹲下策略（`model_5741.pt`，随包附带；策略细节见仓库 `real2sim/rl_squat/HANDOFF.md`）之上开发上肢抓取。
> 场景：1.20 × 0.60 × 0.80 m 的 table_3，桌面贴 4 张 AprilTag（ID 10–13），桌子为 10 kg 动态刚体，
> 机器人底座也是动态的，腿由蹲下策略闭环控制，上身由滑块遥操作。
> 入口脚本：`grasp_teleop_table3_policy.py`

---

## 1. 一页速览

| 问题 | 答案 |
|---|---|
| 这是什么 | table_3 + AprilTag + 蹲下策略 + 上身滑块遥操作的 Isaac Sim 场景与脚本 |
| 腿怎么控制 | 策略 100 Hz、物理 200 Hz；12 个腿关节 = IK 高度参考 + RL 残差 |
| 上身怎么控制 | 每个关节一个滑块；左臂/左手自动镜像到右侧（同 `keyboard_grasp_teleop.py`） |
| 桌子能不能动 | 能，动态刚体，总质量 10 kg（桌面 6 + 4 条腿各 1） |
| 怎么快速看 | GUI 运行下面的命令；拖高度滑块即可下蹲/站起 |
| 已验证精度 | 站立 1.005 m：−0.8 mm；下蹲 0.90 m：−0.9 mm，900 步不摔；0.78 m 约 10 s 失稳（运动学极限） |
| 主要坑 | **USD 角驱动增益是"每度"，训练是"每弧度"**，写入时必须 ×π/180（见 §5.2） |

```bash
cd <本目录>
OMNI_KIT_ACCEPT_EULA=YES /home/aris/venvs/isaacsim/bin/python \
    grasp_teleop_table3_policy.py            # GUI
```

---

## 2. 文件清单

**本目录是自包含的**：资产、策略、URDF 都已复制进来，整包可以直接压缩发给别人
（约 88 MB，无任何指向仓库其他目录的引用）。

脚本与场景：

| 文件 | 作用 |
|---|---|
| `grasp_teleop_table3_policy.py` | **主入口**。加载场景、跑腿策略、上身滑块 GUI、摔倒复位、记录 seed |
| `keyboard_grasp_teleop.py` | 上肢 GUI/滑块/镜像/限位/seed 记录的基础实现，主脚本以 `import ... as base` 复用 |
| `table_3_tagged_teleop_scene.usda` | **teleop 场景**（推荐使用）。在 tagged 场景上把 `Table2` 设为动态（`physics:kinematicEnabled = false`） |
| `table_3_tagged_scene.usda` | 不带 teleop 覆盖层的 tagged 场景（桌子本来就是动态）。仅被上面那个文件 subLayer |
| `table_3_tagged.usda` | tagged 桌资产：引用 `./table_3/table_3.usda`，并在桌面加 4 个平贴 quad（tag patch） |
| `make_table3_tags.py` | 生成 tag 图片/PDF/布局 json/tagged 桌资产；改 tag 位置或尺寸时改这里 |
| `apriltag/tag36h11_id{10,11,12,13}_100mm.png/.pdf` | 4 张 DICT_APRILTAG_36h11 码（100 mm 码 + 25 mm 静区，125 mm patch） |
| `apriltag/table_3_tag_placement.pdf` | 贴纸位置示意（可直接打印，1:1） |
| `apriltag/tag_layout.json` | 4 个 tag 在桌面坐标系下的位姿（法向 +z，上方向指向桌心） |

包内资产：

| 路径 | 作用 |
|---|---|
| `scene_usd/robot_scene.usda` | 机器人（`t800pro/serial_t800pro_contact_grasp.usda`）、地面、材质。**已裁剪**：不含旧桌/桶 |
| `scene_usd/scene_base.usd` | 底层包装（地面、环境、相机、物理场景、`RobotMount` 默认位姿） |
| `scene_usd/t800pro/` | 机器人 USD 资产链（`serial_t800pro.usd` + `configuration/` + 3 个变体层） |
| `scene_usd/{lighting,textures}/` | 灯光与地面贴图 |
| `table_3/table_3.usda` | 桌子几何 + 质量参数（10 kg） |
| `data/ik_table.npz` | 高度 → 12 腿关节角的 IK 参考表（pinocchio 由 URDF 生成） |
| `data/grasp_pose.json` | 初始抓取位姿（各关节角），GUI 启动姿势 |
| `policy/model_5741.pt` | 蹲下策略 checkpoint（4.5 MB） |
| `t800pro_43dof/urdf/serial_t800pro.urdf` | 用于 seed 记录的 FK（只解析关节 origin/axis，不需要网格） |
| `seeds/teleop_grasp_seed.json` | "Record seed" 的输出（首次记录时自动创建） |

包外只依赖运行环境本身（Isaac Sim 6.0.1 的 Python）：

```
/home/aris/venvs/isaacsim/bin/python
/home/aris/venvs/isaacsim/lib/python3.12/site-packages/isaacsim/apps/isaacsim.exp.full.kit
```

---

## 3. 场景结构

```
table_3_tagged_teleop_scene.usda
└─ subLayer  table_3_tagged_scene.usda
   ├─ subLayer ./scene_usd/robot_scene.usda                     # 机器人、地面、材质
   └─ def Xform "Table2"  references ./table_3_tagged.usda        # translate = (0.45, 0, 0)
```

> 本包是从 `real2sim/bucket_task_usd` 裁剪出的场景副本：旧桌（table_1）、桶（bucket/bucket_glb）
> 及其材质均已删除，场景层改名为 `scene_usd/robot_scene.usda` 与 `scene_usd/scene_base.usd`。

- 机器人：`/World/RobotMount/Robot`（直接铺开 `serial_t800pro_contact_grasp.usda`），
  底座 `LINK_BASE` 在策略模式下令 `kinematicEnabled = false`。
- 桌子：`/World/Table2`，`PhysicsRigidBodyAPI + PhysicsMassAPI`，`mass = 10`，
  `centerOfMass = (0, 0, 0.63)`，`diagonalInertia = (0.8638, 2.3638, 2.3613)`。
  4 根横梁目前只有几何、无质量（所以总量正好 10 kg）。
  - 想固定桌子：把 `table_3_tagged_teleop_scene.usda` 里的 `physics:kinematicEnabled` 改回 `true`。
  - 想改质量：改 `table_3/table_3.usda` 的 `physics:mass / centerOfMass / diagonalInertia`（当前值与
    "桌面 6 kg + 四腿各 1 kg" 的分布严格一致）。
- 脚：碰撞用 4 个不可见代理盒（`walking_fore_foot / walking_hind_foot / walking_foot_toe / walking_foot_heel`），
  与训练资产完全一致；原始脚网格碰撞被禁用。

---

## 4. 怎么用

### 4.1 GUI

```bash
cd <本目录>          # 换成你解压后的 vision_grasp 路径即可
export OMNI_KIT_ACCEPT_EULA=YES
/home/aris/venvs/isaacsim/bin/python grasp_teleop_table3_policy.py --squat-height 0.90
```

窗口里：

- **Squat height target [m]**：目标底座高度（0.78–1.01），按 0.10 m/s 斜坡跟踪；
- **Base X / Base Y**：站立位置。策略模式下会直接把机器人瞬移到该位置（清零速度）；
- **Record seed / Reset nominal / Zero arms/hands / Respawn**：
  记录抓取 seed / 恢复名义抓取位姿 / 上身清零 / 手动复位到站姿；
- 下面每个上肢关节一个滑杆（左臂、左手；右侧自动镜像）。

策略模式下如果摔倒（高度 < 0.65 m 或倾角 > 60°），会自动复位到站姿并重新跟踪滑块高度。

### 4.2 常用参数

| 参数 | 默认 | 说明 |
|---|---|---|
| `--leg-mode` | `policy` | `policy`：动态底座 + 腿策略；`ik`：运动学底座 + IK 腿（纯上身调试） |
| `--squat-height` | `0.90` | 初始目标高度（range 0.78–1.01） |
| `--height-rate` | `0.10` | 高度指令斜坡速度 m/s |
| `--base-x / --base-y` | `-0.55 / 0.0` | 初始站立位置（桌子在 x=0.45，长 1.2 m，近端面在 x=−0.15） |
| `--scene` | 本目录 tagged teleop 场景 | 换场景用 |
| `--seed-out` | `seeds/teleop_grasp_seed.json` | seed 输出（目录不存在会自动创建） |
| `--leg-gain-scale` | `1.0` | 腿 PD 额外缩放（调试） |
| `--train-arm-gains` | off | 上身改用训练增益（50/0.3 等）而不是遥操作增益 |
| `--neutral-arms` | off | 上身全部置 0（调试） |
| `--hold <m>` | — | 不用策略，纯 PD 保持该高度的 IK 腿姿（排查用） |
| `--debug` | off | 打印观测/动作/目标 |
| `--headless --test-steps N` | 0 | 无界面跑 N 步策略后保存 seed 退出 |

### 4.3 headless 自检

```bash
OMNI_KIT_ACCEPT_EULA=YES /home/aris/venvs/isaacsim/bin/python \
    grasp_teleop_table3_policy.py --leg-mode policy --squat-height 0.90 \
    --headless --test-steps 900 --seed-out /tmp/seed.json
```

输出每 50 步一行 `base_z / target / err`。正常表现：0.90 m 时 err 约 −1 mm 且长期不漂。
如果 err 迅速变负、关节速度出现 ±几 rad/s 的高频抖动，优先检查 §5.2 的增益单位。

---

## 5. 实现要点（改上肢前必读）

### 5.1 主循环

- 物理 200 Hz（`physics_dt=0.005`），策略 100 Hz（每步 2 个物理步）。
- 每步：`policy_step()` 算腿目标 → `push_non_leg()` 写上身目标 → `world.step()` ×2 → `render()`。
- 初始状态：USD 默认是直腿 + `--base-height`，**远超训练 reset 分布**，所以启动时会写入
  IK 站姿（`ik_ref(1.005)`）并把底座放到 1.0121 m，同时设置腿部 armature（与训练一致）。

### 5.2 ⚠ 腿 PD 增益单位（踩过的坑）

训练（Isaac Lab `ImplicitActuator`）的增益是 **N·m/rad**，而 USD `UsdPhysics.DriveAPI`（PhysX）的
角驱动刚度/阻尼是 **每度**。直接写 180/5 会让等效刚度大 57.3 倍：静态保持看起来更"准"，
但策略一闭环就高频振荡、把机器人顶倒。

正确写法（脚本中 `LEG_GAIN_RAD_TO_DEG`）：

```python
base.set_gain(stage, name, kp * (math.pi / 180.0), kd * (math.pi / 180.0))
```

训练值：hip pitch/knee 180/5，hip roll/yaw 100/3，ankle 40/2。
**改腿增益时必须乘这个系数**；改上肢增益（USD 驱动）不需要，因为遥操作增益本来就是按度标定的。

### 5.3 腿策略接口

- 观测 45 维：`base_ang_vel(3) + projected_gravity(3) + (q−default)(12) + qd(12) + last_action(12) + base_height(1) + target_height(1) + height_error(1)`。
- 关节顺序（动作/观测一致，L/R 交错）：`HIP_PITCH_L/R, HIP_ROLL_L/R, HIP_YAW_L/R, KNEE_L/R, ANKLE_PITCH_L/R, ANKLE_ROLL_L/R`。
- 动作 12 维残差：`q_cmd = ik_ref(target_h) + ACTION_SCALE ⊙ a`，
  `ACTION_SCALE = [0.5,0.5, 0.2,0.2, 0.2,0.2, 0.5,0.5, 0.5,0.5, 0.2,0.2]`。
- 目标以**度**写进 USD 驱动，不做限位裁剪（训练也是直接下发，靠物理限位/力矩饱和）。

### 5.4 上身

- `targets[name]`（单位：度）是唯一的上身接口；`push_non_leg()` 会：
  1. `base.mirror_left_to_right(targets)`（把左臂/左手复制到右臂/右手）；
  2. 按 USD 限位裁剪后写驱动。
- 滑块 / 按钮只改 `targets`，不直接写物理。

---

## 6. 在此基础上加"上肢抓取"

1. **动作接口**：在每步循环里给 `targets` 赋值（单位度），例如
   `targets["J13_SHOULDER_PITCH_L"] = nominal + action_scale * a[0]`，再调用 `push_non_leg()`。
2. **观测**：`art.get_joint_positions()/get_joint_velocities()` 给弧度；`art.get_world_pose()` 给底座位姿；
   桌子（如果动态）用 `stage.GetPrimAtPath("/World/Table2")` 的 xform 取位姿。
3. **建议动作形式**：围绕 `data/grasp_pose.json` 的名义位姿做残差，左右臂分开输出（不再用镜像）。
4. **先采 seed 再练**：调滑块到可行抓取位姿 → `Record seed`，输出
   `seeds/teleop_grasp_seed.json`：
   - `joints_deg`：实测关节角（手腕/踝等 FK 不可信关节用指令值，见 `FK_UNTRUSTED`）；
   - 手腕/指尖相对**桌子坐标系**的位姿；
   - `base_sliders`：当时的 `x / y / squat`。
   注意 seed 是相对**当时**的桌子位姿记录的；桌子动态时会移动，记录前最好把桌子固定
   （`kinematicEnabled = true`）或确认桌子没被推动。
5. **和腿解耦**：上肢动作不进入腿策略观测，腿策略只负责高度；上身姿态是腿部的外部扰动，
   手臂越远伸，越需要确认蹲姿高度（建议 ≥0.86 m 时手臂负载更稳）。

---

## 7. 已知限制

- 0.78–0.80 m 接近踝关节运动学极限：长时间保持会缓慢失稳（实测 0.78 m 约 10 s），
  0.86 m 以上稳定；需要更低的工作高度时先评估是否改脚/改 IK 表。
- 腿策略没有 yaw 观测，长时间可能有航向漂移；`Base X/Y` 是瞬移，不是行走。
- 桌子 10 kg 偏轻（横梁无质量），抬起来会显得"发飘"；如需真实的抬升手感，
  把横梁质量从 10 kg 里分出来并重算质心/惯量。
- 4 个脚碰撞代理盒没有显式绑定 `RobotFoot` 材质（场景里的材质绑在被禁用的原始碰撞网格上），
  目前用 PhysX 默认摩擦；需要更贴近训练时再补。
- AprilTag 贴在桌面而不是端面：端面没有实体面板，贴侧面会悬空且挡抓取。
- `Record seed` 的 FK 对手腕/踝关节不可信，这些关节记录的是指令值（`fk_untrusted_joints` 字段列出）。
