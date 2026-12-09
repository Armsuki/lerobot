#!/usr/bin/env bash
# =============================================================================
# 重扫命令清单：躯干(2) + 右臂(7)，共 9 关节 / 11 次扫描
#
# ⚠️ 不要 `bash rescan.sh` 一把梭！要【扫一个 → 验一个 → 过了再扫下一个】。
#    每个关节扫完立刻跑：
#       python vive_calib/verify_scan.py --csv scan3/sweep_xxx.csv --joint xxx
#    过了才继续，不过就调基站重扫本关节。
#
# 前置（一次）：
#   1. 摆好"手臂向外"零位（和上次左臂扫描同一个安全姿态）。
#   2. x86 的 sender 已在推流；用 monitor.py 确认 WM 名映射：
#         python vive_calib/monitor.py --base-dev WM0 --probe-dev WM2 --head-dev WM1
#      高度从低到高：WM0=基座(最低) WM1=胸口(中间) WM2=探针(最高)。
#      ⚠️ sender 重启后 WM 名可能变，务必每次重扫前重新确认。
#   3. 基站摆放：两站对角(从 tracker 看 ~60-90°)、别同侧、别太近、两站都别被挡。
#      不要只看 σ——σ=0 也可能出错。场景求解器错有 3 种形态，verify_scan 三个量各抓一种：
#        ① 半径（镜像倍数 0.85~1.15 或两速度差<5%）→ 抓 scale 拉伸
#        ② 轴方向（夹角<10°）→ 抓 shear 拧轴
#        ③ 零位自洽比 dist(M,圆心)/半径 ≈1.00（偏离<2%）→ 抓 M 瞬态
#      三个全绿才收；任何一个红，调基站重扫本关节。
# =============================================================================
set -euo pipefail

CONFIG="configs/agv_class_ADC2.yaml"   # ⚠️ 改成你上次扫描用的那个 config（机器实际那份）
BASE=WM0  PROBE=WM2  CHEST=WM1
mkdir -p scan3

echo "=== 先扫 trunk（地基，务必先验干净再扫臂）==="

# --- trunk_j1：扫两个速度做一致性检查（躯干没镜像） ---
python vive_calib/acquire.py --config "$CONFIG" --joint trunk_joint_1 \
  --lo -75 --hi 85 --speed 2 --goto-speed 5 --settle 3 \
  --base-dev "$BASE" --probe-dev "$PROBE" --chest-dev "$CHEST" \
  --out scan3/sweep_trunk_j1.csv  --m-out scan3/M_trunk_j1.json
# 第二个速度（speed 4），验证： python vive_calib/verify_scan.py --csv scan3/sweep_trunk_j1.csv --csv2 scan3/sweep_trunk_j1_b.csv --joint trunk_j1
python vive_calib/acquire.py --config "$CONFIG" --joint trunk_joint_1 \
  --lo -75 --hi 85 --speed 4 --goto-speed 5 --settle 3 \
  --base-dev "$BASE" --probe-dev "$PROBE" --chest-dev "$CHEST" \
  --out scan3/sweep_trunk_j1_b.csv --m-out scan3/M_trunk_j1_b.json

# --- trunk_j2 ---
python vive_calib/acquire.py --config "$CONFIG" --joint trunk_joint_2 \
  --lo -40 --hi 55 --speed 2 --goto-speed 5 --settle 3 \
  --base-dev "$BASE" --probe-dev "$PROBE" --chest-dev "$CHEST" \
  --out scan3/sweep_trunk_j2.csv  --m-out scan3/M_trunk_j2.json
python vive_calib/acquire.py --config "$CONFIG" --joint trunk_joint_2 \
  --lo -40 --hi 55 --speed 4 --goto-speed 5 --settle 3 \
  --base-dev "$BASE" --probe-dev "$PROBE" --chest-dev "$CHEST" \
  --out scan3/sweep_trunk_j2_b.csv --m-out scan3/M_trunk_j2_b.json

echo "=== 右臂：每关节单速度(3°/s)，扫完立即比左臂镜像 ==="

# right_j1（肩yaw）—— 先扫它当"探路"，验过证明场景对了再扫 j2..j7
python vive_calib/acquire.py --config "$CONFIG" --joint right_arm_joint_1 \
  --lo -80 --hi 80 --speed 3 --goto-speed 10 --settle 2 \
  --base-dev "$BASE" --probe-dev "$PROBE" --chest-dev "$CHEST" \
  --out scan3/sweep_right_j1.csv --m-out scan3/M_right_j1.json
# 验： python vive_calib/verify_scan.py --csv scan3/sweep_right_j1.csv --joint right_j1

python vive_calib/acquire.py --config "$CONFIG" --joint right_arm_joint_2 \
  --lo -65 --hi 85 --speed 3 --goto-speed 10 --settle 2 \
  --base-dev "$BASE" --probe-dev "$PROBE" --chest-dev "$CHEST" \
  --out scan3/sweep_right_j2.csv --m-out scan3/M_right_j2.json

python vive_calib/acquire.py --config "$CONFIG" --joint right_arm_joint_3 \
  --lo -70 --hi 90 --speed 3 --goto-speed 10 --settle 2 \
  --base-dev "$BASE" --probe-dev "$PROBE" --chest-dev "$CHEST" \
  --out scan3/sweep_right_j3.csv --m-out scan3/M_right_j3.json

python vive_calib/acquire.py --config "$CONFIG" --joint right_arm_joint_4 \
  --lo -55 --hi 75 --speed 3 --goto-speed 10 --settle 2 \
  --base-dev "$BASE" --probe-dev "$PROBE" --chest-dev "$CHEST" \
  --out scan3/sweep_right_j4.csv --m-out scan3/M_right_j4.json

python vive_calib/acquire.py --config "$CONFIG" --joint right_arm_joint_5 \
  --lo -90 --hi 90 --speed 3 --goto-speed 10 --settle 2 \
  --base-dev "$BASE" --probe-dev "$PROBE" --chest-dev "$CHEST" \
  --out scan3/sweep_right_j5.csv --m-out scan3/M_right_j5.json

python vive_calib/acquire.py --config "$CONFIG" --joint right_arm_joint_6 \
  --lo -50 --hi 100 --speed 3 --goto-speed 10 --settle 2 \
  --base-dev "$BASE" --probe-dev "$PROBE" --chest-dev "$CHEST" \
  --out scan3/sweep_right_j6.csv --m-out scan3/M_right_j6.json

python vive_calib/acquire.py --config "$CONFIG" --joint right_arm_joint_7 \
  --lo -70 --hi 110 --speed 3 --goto-speed 10 --settle 2 \
  --base-dev "$BASE" --probe-dev "$PROBE" --chest-dev "$CHEST" \
  --out scan3/sweep_right_j7.csv --m-out scan3/M_right_j7.json

echo "=== 全部扫完后，回开发机跑 assemble.py 全量装配 ==="
