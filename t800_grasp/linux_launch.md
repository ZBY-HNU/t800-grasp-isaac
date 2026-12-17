# T800 Pro 云端常用指令速查

> **注意**：VNC 桌面终端默认是 `vipuser`，跑仿真前**必须先切 `root` 或在 SSH (`root`) 里带 `DISPLAY=:0` 执行**，否则会报 `user.config.json` 权限错并黑屏。

---

## 1. 连接服务器 & 启动 VNC

```bash
# 本地 Windows 终端 SSH 登录（电信优先，移动备用 223.109.239.11；重启实例后端口以控制台为准）
ssh root@180.127.11.169 -p 21424

# 启动 VNC（启动后浏览器访问 http://180.127.11.169:21476/vnc.html ，密码 t800grasp）
bash /root/start_vnc.sh
```

---

## 2. 运行仿真（推荐在 SSH `root` 终端执行，画面会自动弹到 VNC）

```bash
cd /root/vision_grasp_handoff
source /root/venvs/isaacsim/bin/activate
export DISPLAY=:0
export XAUTHORITY=/run/user/1000/gdm/Xauthority
export OMNI_KIT_ACCEPT_EULA=YES

# ① 标准水平包握桌腿 + 真实视觉 + 3D 实时画面（默认锁定站位 -0.50, 0.0, 0.68m；跑完窗口不关）
python -m t800_grasp.run_grasp --mode table_leg --leg-mode ik --hold-seconds 12

# ② 无界面快速验收（自动保存 5 张核查图与指标 JSON）
python -m t800_grasp.run_grasp --mode table_leg --leg-mode ik --hold-seconds 12 --headless

# ③ 测试从任意初始高度（如 0.95 m / 1.00 m）在线下蹲收敛到最佳高度
python -m t800_grasp.run_grasp --mode table_leg --leg-mode ik --init-stand-z 0.95 --hold-seconds 12 --headless

# ④ 联动同事动态下肢策略（model_5741.pt，3D 画面）
python -m t800_grasp.run_grasp --mode table_leg --leg-mode policy --hold-seconds 12

# ⑤ 众擎官方 ROS 2 SDK 仿真在环（双进程，与真机 100% 同协议，ROS_DOMAIN_ID=69）
# 终端 A（虚拟真机硬件桥，驱动 Isaac Sim，可加 --headless 或 --record-video xxx.mp4）
export ROS_DOMAIN_ID=69
export RMW_IMPLEMENTATION=rmw_cyclonedds_cpp
export LD_LIBRARY_PATH=/root/venvs/isaacsim/lib/python3.12/site-packages/isaacsim/exts/isaacsim.ros2.core/jazzy/lib:$LD_LIBRARY_PATH
python -m t800_grasp.adapters.isaac_engineai_bridge --leg-mode ik --init-stand-z 1.00

# 终端 B（控制端 —— 上真机时只需加 --real-time 并关掉终端 A，代码零改动）
export ROS_DOMAIN_ID=69
export RMW_IMPLEMENTATION=rmw_cyclonedds_cpp
export LD_LIBRARY_PATH=/root/venvs/isaacsim/lib/python3.12/site-packages/isaacsim/exts/isaacsim.ros2.core/jazzy/lib:$LD_LIBRARY_PATH
python -m t800_grasp.run_grasp --backend engineai_ros2 --mode table_leg --init-stand-z 1.00 --hold-seconds 12

# ⑥ 真机纯上肢调试模式（配合众擎自带 lower_body_balance 站立平衡 + 垫高桌子约 25~30 cm）
#    先切真机到 lower_body_balance（手柄 [LB, CROSS_X_DOWN] 或 /motion/set_motion_state），挂好龙门架！
#    6a. 第一步（最安全）：无桌空跑校验（拿打印的二维码纸对着相机，0.3 倍慢速 + 0.5 倍柔顺刚度，只伸手不夹紧）
ROS_DOMAIN_ID=69 RMW_IMPLEMENTATION=rmw_cyclonedds_cpp \
  python -m t800_grasp.run_grasp --backend engineai_ros2 --real-time --upper-body-only --dry-run \
    --speed 0.3 --gain-scale 0.5 --camera-topic /camera/cam_head/color/image_raw --camera-info-topic /camera/cam_head/color/camera_info

#    6b. 第二步：垫高桌子后纯上肢抓桌腿（只抓稳保持 12 s 不抬桌，走 /motion/joint_override_command 绝不碰下肢）
ROS_DOMAIN_ID=69 RMW_IMPLEMENTATION=rmw_cyclonedds_cpp \
  python -m t800_grasp.run_grasp --backend engineai_ros2 --real-time --upper-body-only \
    --speed 0.4 --gain-scale 0.6 --hold-seconds 12 \
    --camera-topic /camera/cam_head/color/image_raw --camera-info-topic /camera/cam_head/color/camera_info

#    6c. 第三步（可选）：抓稳后尝试纯上肢微抬（加 --lift-plan A，下肢依然保持站立不动）
ROS_DOMAIN_ID=69 RMW_IMPLEMENTATION=rmw_cyclonedds_cpp \
  python -m t800_grasp.run_grasp --backend engineai_ros2 --real-time --upper-body-only --lift-plan A \
    --speed 0.4 --gain-scale 0.8 --hold-seconds 12

# ⑦ 仿真预演“垫高桌子 +0.30m + 站立 0.98m + 纯上肢覆盖控制（JointOverrideCommand）”
# 终端 A（仿真桥：动态站立 0.98m + 桌子整体垫高 0.30m）
python -m t800_grasp.adapters.isaac_engineai_bridge --leg-mode policy --init-stand-z 0.98 --table-elevate-m 0.30
# 终端 B（纯上肢控制器：走 /motion/joint_override_command，只抓稳不蹲不抬）
python -m t800_grasp.run_grasp --backend engineai_ros2 --upper-body-only --init-stand-z 0.98 --hold-seconds 12

# ⑧ 纯 Python 离线自检（不启 Isaac Sim，15 秒）
python -m t800_grasp.tests.test_offline
```

*(若必须在 VNC 桌面终端里直接敲，先执行 `sudo -i` 切到 `root`，再运行上面的命令。)*

---

## 3. 查看结果 / 截图 / 停进程

```bash
# 看结构化安全与抓取指标 JSON
cat /root/vision_grasp_handoff/t800_grasp/outputs/table_leg_metrics.json

# 看 5 张核查截图目录
ls -lh /root/vision_grasp_handoff/t800_grasp/outputs/verify_frames/

# 强制停止卡住的仿真
pkill -9 -f run_grasp

# 看 GPU 显存占用
nvidia-smi
```

---

## 4. 常用参数速查

| 参数 | 默认值 / 可选值 | 说明 |
| --- | --- | --- |
| `--mode` | `table_leg` | 抓取方式：水平包握桌腿（默认锁定） |
| `--leg-mode` | `ik` / `policy` | `ik` = 固定骨盆+运动学下蹲（调上肢/任意高度）；`policy` = 动态下肢策略 |
| `--backend` | `isaac` / `engineai_ros2` | 单进程 Isaac 仿真 / 众擎官方 ROS 2 双进程在环或真机后端 |
| `--upper-body-only` | 开关 | **纯上肢调试模式**：跳过下肢下蹲、走 `/motion/joint_override_command` 绝不发下肢指令，默认只抓稳不抬 |
| `--lift-plan` | `none` / `A` / `B` | 抬升方式：`none`（只抓不抬，纯上肢默认）/ `A`（纯上肢微抬）/ `B`（下肢起身抬桌，全身默认） |
| `--dry-run` | 开关 | **无桌空跑校验**：跑视觉+IK+慢速伸手预览，不夹紧不抬桌 |
| `--cmd-mode` | `auto` / `override` / `joint_command` | 众擎 ROS 2 指令话题模式：`auto` 在纯上肢下自动用 `/motion/joint_override_command` |
| `--gain-scale` | `1.0` | 众擎 ROS 2 上肢刚度/阻尼缩放（首次上真机推荐 `0.5`） |
| `--camera-topic` / `--camera-info-topic` | `/camera/left/...` | 真机头部相机 RGB 与内参话题名（可按实机话题覆盖） |
| `--override-topic` | `/motion/joint_override_command` | 众擎上肢覆盖控制话题名（`--cmd-mode override` / 纯上肢模式使用） |
| `--use-yaml-camera-info` | 开关 | 若真机不发布 `camera_info`，直接使用 `table_params.yaml` 内参 |
| `--table-elevate-m` | `0.0` | 仅仿真有效：运行时把桌子垫高 N 米（如 `0.30` 模拟真机垫高桌子，零改 USD） |
| `--real-time` | 开关 | 仅 `--backend engineai_ros2` 有效：切为真机 100 Hz 挂钟实时模式 |
| `--base-x` / `--base-y` | `-0.50` / `0.0` | 机器人固定站位 X/Y（m） |
| `--init-stand-z` | `0.68`（真机纯上肢默认 `1.00`） | 初始骨盆站高（m），可改 `0.95` / `0.98` / `1.00` |
| `--hold-seconds` | `12.0` | 抓稳/抬起后的保持监控时长（s） |
| `--speed` | `1.0` | 上肢动作速度倍率（如 `0.3`～`0.5` 慢放观察） |
| `--headless` | 开关 | 无界面模式（只跑物理与保存截图/指标） |
| `--verify-frames-dir` | `t800_grasp/outputs/verify_frames` | 5 张核查截图输出目录 |
| `--output-dir` | `t800_grasp/outputs` | 安全审计指标 JSON 输出目录 |
| `--table-yaml` / `--modes-yaml` | `configs/*.yaml` | 指定自定义桌子/模式配置文件路径 |

---

## 5. 版本管理：查看、切换并启动指定历史版本

### 已有已验证版本标签（Git Tags）
| 标签名 | 说明 |
| --- | --- |
| `baseline-v1.0-horiz-table-leg` | 首次定型的水平包握桌腿（食指位于横梁下 `beam_clearance_z=0.055`，外层下肢限位，SDK 适配） |
| `baseline-v1.1-z-converged` | 加入两段式柔顺起抬 + 低视角高度细调，`0.68 / 0.95 / 1.00 m` 三组初始高度全部 `success=True` (`CAUTION`)，含 `12_14baseline.md` |
| `baseline-v1.2-sdk-sim-loop` | 在 v1.1 基础上完成**众擎官方 ROS 2 SDK 双进程仿真在环验收**（`--backend engineai_ros2` + `isaac_engineai_bridge.py`）、精简旧分支代码，并附《算法说明.md》与《新窗口交接提示词.md》 |
| **`baseline-v1.3-upper-real-pd-gc`（当前推荐）** | 真机纯上肢调试基线：默认全栈官方实机 PD（`120/30/20 N·m/rad`）+ `500 Hz` + 真实手指摩擦（`0.50/0.40`）+ URDF 解析重力补偿前馈 + 43-DoF `/motion/joint_override_command` + 真双侧对向触觉闭环 + `beam_clearance_z=0.036`（虎口紧贴横梁正下方，落地桌深蹲放宽至 `0.699 m`） |

### 在终端切换到某一个版本并运行
```bash
# 1) 查看全部可用版本标签（本地 Windows Git Bash / PowerShell 或云端仓库目录均适用）
git tag -n

# 2) 切换到指定版本（例如切到 v1.2 / v1.1 / v1.0）
git checkout baseline-v1.2-sdk-sim-loop
# 若要切回旧版：git checkout baseline-v1.1-z-converged

# 3) 切完版本后，直接运行第 2 节的启动命令即可，例如：
cd /root/vision_grasp_handoff
source /root/venvs/isaacsim/bin/activate
export DISPLAY=:0
export XAUTHORITY=/run/user/1000/gdm/Xauthority
export OMNI_KIT_ACCEPT_EULA=YES
python -m t800_grasp.run_grasp --mode table_leg --leg-mode ik --init-stand-z 1.00 --hold-seconds 12

# 4) 测完切回最新主线 main
git checkout main
```

### 云端重新开机后一键同步本地最新代码到云端（在本地 Windows PowerShell 执行）
```powershell
# 端口按智星云最新 SSH 端口替换（当前为 21424）
scp -P 21424 -r e:\vision_grasp_handoff\t800_grasp\adapters e:\vision_grasp_handoff\t800_grasp\configs e:\vision_grasp_handoff\t800_grasp\core e:\vision_grasp_handoff\t800_grasp\eval e:\vision_grasp_handoff\t800_grasp\tests e:\vision_grasp_handoff\t800_grasp\run_grasp.py e:\vision_grasp_handoff\t800_grasp\linux_launch.md e:\vision_grasp_handoff\t800_grasp\12_14baseline.md e:\vision_grasp_handoff\t800_grasp\算法说明.md e:\vision_grasp_handoff\t800_grasp\新窗口交接提示词.md root@180.127.11.169:/root/vision_grasp_handoff/t800_grasp/
```
