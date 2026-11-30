# leader（试教臂）零重力漂浮指南

## 概述

零重力漂浮（zero-gravity float）让 leader 试教臂"拖到哪停哪"：拖动时重力被电机补偿、
手感轻（丝滑），松手后尽量保持姿态、不掉落。用于遥控示教时减轻手扶压力。

**目标关节**：承重关节 **肩1（l1）、肩2（l2）、肘2（l4）**（左右臂对称，共 6 个）。
腕部关节（l3/l5/l6/l7）重力矩小，不需要零重力（disable 自由，手动控制轻松）。

**核心目标（务实，不求百分百零重力）**：
1. 丝滑（kd 小）；
2. 松手尽量保持，保持不了至少减轻手扶压力（部分补偿可接受）；
3. **绝对不能自转**（安全第一，防止遥控时打乱角度）。

## 完整链路（4 步）

```
θ_zero 读取 → 采样(θ,τ) → DH 最小二乘拟合 → 零重力漂浮
```

采用 **DH 结构重力模型 + 采样拟合**（免 mass/COM，免精确物理模型）：

- 用 DH 参数（α/a/d/θ_zero）构造正向运动学，把每个关节的重力矩展开成 θ₁~θ₇ 的
  sin/cos 线性组合（**含末端耦合**）；
- 用采样数据拟合质量参数（mass×COM 的组合）；
- 运行时 CST 下发 `τ = G(θ)`（含耦合），拖肩时末端姿态变了补偿跟着调。

## 日常使用（已标定好）

```bash
python scripts/zero_g_float_model.py --coefs gravity_dh_coefs.json --model dh \
    --joints left_arm_joint_1,left_arm_joint_2,left_arm_joint_4 \
    --backup-kp 0 --kd 2
```

关键参数：
- `--joints`：漂浮关节（默认全 14 个，遥控场景用承重三关节 l1/l2/l4）；
- `--backup-kp`：兜底弹簧增益，0 最轻（无 rubber-band 拉回）；
- `--kd`：阻尼，1~2 丝滑，太大有粘滞感、太小会振荡；
- `--model dh|single`：dh=含耦合（推荐），single=单关节 sin/cos。

## 遥操作采集（record）——零重力漂浮集成

零重力漂浮已集成到 `python -m lerobot.record` 和 `python -m lerobot.teleoperate`，
在 teleop 配置里打开 `zero_gravity` 开关即可，无需改代码。

```bash
python -m lerobot.record \
    --robot.type=supre_robot_follower \
    --teleop.type=supre_robot_leader \
    --teleop.zero_gravity=true \
    --teleop.zero_gravity_coefs_path=/实际路径/gravity_dh_coefs.json \
    --teleop.zero_gravity_kd=2.0 \
    --teleop.zero_gravity_max_torque=500.0 \
    --dataset.repo_id=你的数据集id \
    --dataset.root=数据集保存路径 \
    --dataset.single_task=任务描述 \
    --dataset.episode_time_s=60 \
    --dataset.num_episodes=50
```

要点：
- 零重力只作用于 leader 承重关节 l1/l2/l4，record 记录的仍是各关节**实际位置**（get_action 读位置），零重力只是让拖动手感轻；
- `zero_gravity_coefs_path` 指向机器人机上 `gravity_dh_coefs.json` 的实际路径；
- 遥操作版**无速度检测**（独立脚本的 `--max-omega` 会误伤正常拖动），安全靠 θ 钳位 + max_torque 钳位；
- `python -m lerobot.teleoperate` 用法相同，只是没有 `--dataset.*` 参数。

相关代码：`src/lerobot/teleoperators/supre_robot_leader/zero_gravity.py`（ZeroGravityFloat 类）。

## 重新标定流程（换电机/换机械结构时才需要）

```bash
# 1. 读 θ_zero（自然下垂姿态下编码器读数）
python scripts/read_leader_zero.py

# 2. 完整采样（到关节限位 + 承重关节两两组合），左右臂分开
python scripts/collect_gravity_full.py --side left  --out gravity_full_left.jsonl
python scripts/collect_gravity_full.py --side right --out gravity_full_right.jsonl

# 3. DH 拟合（生成 gravity_dh_coefs.json）
python scripts/fit_gravity_dh.py \
    --full-left gravity_full_left.jsonl --full-right gravity_full_right.jsonl \
    --out gravity_dh_coefs.json

# 4. 回到"日常使用"命令
```

## 关键坑和经验（务必读）

1. **CSP 使能顺序**：leader 的 PP 行星电机，`configure_csp_mode` 使能瞬间会去追
   `0x607A` 里的旧目标（跳回自然下垂）。正确顺序 = **先切 CSP（不使能）→ 预载
   0x607A=当前实际位置 → 裸控制字 0x06→0x07→0x0F 使能**。见 `collect_gravity_full.py`
   的 `_enable_hold` / `EyouMotorHardware._relatch_csp`。

2. **单关节模型有耦合局限**：`τ=A·sinθ+B·cosθ+C` 只依赖本关节角度，不知道末端姿态。
   拖肩时末端跟着动，补偿就偏（肩部"保持不住 + 自己动"）。**DH 含耦合模型解决**，
   末端姿态变化时肩关节补偿好 26~40%。

3. **采样范围要覆盖实际工作范围**：模型只在采样范围内准，超出是外推（会反向自转）。
   采样按 `profiles/robot2_trunk.yaml` 的关节限位来，一次采到位。

4. **承重关节两两组合要采够**：l1×l2、l1×l4、l2×l4 各 9 点。之前 l2×l4 只采 2 点，
   导致"肘2 转动时肩2 过度补偿"。

5. **θ 钳位防自转**：G(θ) 计算时把角度钳在采样范围，超出用边界值——宁可"补偿不足、
   轻轻掉"，也不外推反向自转。加 `--max-omega` 速度检测兜底（连续超限自动停）。

6. **回锁 CSP 失败**（l2 等关节结束漂浮时 CST→CSP 切换失败，掉电抱闸）：不影响安全，
   且每次跑脚本都重新 init + enable，所以日常使用不受影响。暂未修。

7. **0x6072 = 2000（最大扭矩）**：电机峰值扭矩约 2 倍额定，肩肘大角度（±90°+）重力矩
   在限制内，能保持。

## 文件清单

**核心（最终使用）**：
- `scripts/zero_g_float_model.py` — 零重力漂浮（single/dh）
- `scripts/fit_gravity_dh.py` — DH 拟合 + DH 参数/正向运动学
- `scripts/collect_gravity_full.py` — 完整采样（到限位 + 承重组合）
- `gravity_dh_coefs.json` — DH 系数（覆盖限位）

**备选/过程**：
- `scripts/read_leader_zero.py` — 读 θ_zero
- `scripts/fit_gravity.py` + `gravity_coefs.json` — 单关节模型（single 备选）

**数据**：
- `gravity_full_left.jsonl` / `gravity_full_right.jsonl` — 完整采样数据
