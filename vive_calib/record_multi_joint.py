#!/usr/bin/env python3
"""vive_calib/record_multi_joint.py — 录多关节随机位姿（第二道闸 FK 自洽验证数据）。

安全约束：
  - 移动速度 ≤ --speed（默认 15°/s）
  - 各关节在零位附近 ±--range（默认 25°）内随机，动作小、避免碰撞
  - 每个位姿到位后静止 --settle 秒，再录 --duration 秒平均
  - 随机角度 clamp 到关节标定限位

⚠️ 零位要摆成和单关节扫时**同一个「手臂向外」安全姿态**，±range 内不撞身体。

用法：
  python record_multi_joint.py --config configs/xxx.yaml --n 30 \
      --range 25 --speed 15 --base-dev WM0 --probe-dev WM1 --out multi_joint.csv
"""
import argparse
import csv
import sys
import time
from pathlib import Path

import numpy as np

_HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(_HERE.parent / "src"))

from lerobot.model.skeleton import quat_to_rot, rot_to_quat  # noqa: E402
from receiver import PoseReceiver  # noqa: E402


def pose_to_matrix(pos, quat):
    T = np.eye(4)
    T[:3, :3] = quat_to_rot(*quat)
    T[:3, 3] = pos
    return T


def matrix_to_pose(T):
    return T[:3, 3], rot_to_quat(T[:3, :3])


def rel_pose(latest, base_dev, probe_dev):
    _, _, p0, q0 = latest[base_dev]
    _, _, p2, q2 = latest[probe_dev]
    return np.linalg.inv(pose_to_matrix(p0, q0)) @ pose_to_matrix(p2, q2)


def move_to(robot, obs_names, targets, tol=1.0, timeout=120.0, speed=15.0):
    """限速移动到目标位姿（speed 度/秒，每步最多 speed*dt）。"""
    dt = 0.05
    t0 = time.monotonic()
    while time.monotonic() - t0 < timeout:
        cur = robot.get_current_position()
        errs = {n: targets[n] - cur[n] for n in obs_names}
        if max(abs(e) for e in errs.values()) <= tol:
            return True
        step = speed * dt
        action = {f"{n}.pos": cur[n] + max(-step, min(step, errs[n])) for n in obs_names}
        robot.send_action(action)
        time.sleep(dt)
    return False


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", required=True)
    ap.add_argument("--n", type=int, default=30, help="随机位姿个数")
    ap.add_argument("--range", type=float, default=25.0, help="各关节偏离零位最大角(度)")
    ap.add_argument("--speed", type=float, default=15.0, help="移动速度(度/秒)，≤15")
    ap.add_argument("--settle", type=float, default=2.0, help="到位后静止秒数")
    ap.add_argument("--duration", type=float, default=2.0, help="录位姿平均秒数")
    ap.add_argument("--base-dev", default="WM0")
    ap.add_argument("--probe-dev", default="WM2")
    ap.add_argument("--joints", default=None,
                    help="逗号分隔只随机动的关节名；默认 None=动所有观测关节。"
                         "左臂验 FK 用 --joints left_arm_joint_1,...,left_arm_joint_7 "
                         "（trunk/右臂锁零位，避免无关运动和磕碰）")
    ap.add_argument("--port", type=int, default=12345)
    ap.add_argument("--out", required=True)
    ap.add_argument("--seed", type=int, default=0)
    args = ap.parse_args()

    if args.speed > 15.0:
        sys.exit(f"速度 {args.speed}°/s 超上限，请 ≤15°/s")

    # 机器人
    from lerobot.tasks.config import load_config_from_yaml
    from lerobot.robots import make_robot_from_config
    cfg = load_config_from_yaml(args.config)
    robot = make_robot_from_config(cfg.robot_config)
    robot.connect()
    obs_names = robot.observation_joint_names

    # 只随机动的关节（--joints）；其余锁零位
    move_names = obs_names
    if args.joints:
        move_names = [n.strip() for n in args.joints.split(",")]
        bad = [n for n in move_names if n not in obs_names]
        if bad:
            sys.exit(f"关节 {bad} 不在观测关节 {obs_names}")
        print(f"只动关节: {move_names}")

    # 零位（须与单关节扫同一「手臂向外」姿态）
    neutral = robot.get_current_position()
    print(f"零位: { {n: round(v, 1) for n, v in neutral.items()} }")

    # 各关节限位
    limits = {}
    for n in obs_names:
        try:
            lim = robot.calibration_limits[n]
            limits[n] = (float(lim.min_position), float(lim.max_position))
        except Exception:
            limits[n] = (neutral[n] - args.range, neutral[n] + args.range)

    rx = PoseReceiver("0.0.0.0", args.port)
    rng = np.random.default_rng(args.seed)

    header = ["pose_id"] + obs_names + ["tx", "ty", "tz", "qx", "qy", "qz", "qw"]
    out_rows = []

    for i in range(args.n):
        targets = dict(neutral)  # 未指定关节锁零位
        for n in move_names:
            dev = rng.uniform(-args.range, args.range)
            lo, hi = limits[n]
            targets[n] = float(np.clip(neutral[n] + dev, lo, hi))

        print(f"[{i+1}/{args.n}] 移动（{args.speed}°/s）...")
        if not move_to(robot, obs_names, targets, tol=1.0, speed=args.speed):
            print("  ⚠️ 移动超时，跳过")
            continue
        time.sleep(args.settle)

        # 静止平均录 T2_in_T0
        Ts = []
        t0 = time.monotonic()
        while time.monotonic() - t0 < args.duration:
            while rx.poll(timeout=0.001) is not None:
                pass
            latest = rx.get_latest()
            if args.base_dev in latest and args.probe_dev in latest:
                Ts.append(rel_pose(latest, args.base_dev, args.probe_dev))
        if not Ts:
            print("  ⚠️ 没收到位姿，跳过")
            continue
        T = np.mean(np.array(Ts), axis=0)
        pos, quat = matrix_to_pose(T)
        cur = robot.get_current_position()
        rel_angles = [cur[n] - neutral[n] for n in obs_names]
        out_rows.append([i] + rel_angles + list(pos) + list(quat))
        print(f"  ✓ 录得 pos={np.round(pos,3)} quat={np.round(quat,4)}")

    # 回零位
    print("回零位...")
    move_to(robot, obs_names, neutral, speed=args.speed)

    with open(args.out, "w", newline="") as f:
        w = csv.writer(f)
        w.writerow(header)
        w.writerows(out_rows)
    print(f"已写 {args.out}，共 {len(out_rows)}/{args.n} 个位姿")

    try:
        robot.disconnect()
    except Exception:
        pass


if __name__ == "__main__":
    main()
