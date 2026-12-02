#!/usr/bin/env python3
"""vive_calib/acquire.py — 半自动采集主脚本（阶段 4，跑在 Jetson）。

职责：
  1. 用户先把机器人摆到「零位姿」（θ=0 参考位姿），脚本读当前角作为各关节零点。
  2. 录零位姿 M = 静止平均 T2_in_T0（探针 tracker 相对基座 tracker）。
  3. 目标关节从 lo 慢扫到 hi（其它关节锁零点），同步录 (t, θ, T2_in_T0) 到 CSV。

用法（Jetson 上，lerobot conda 环境；需先跑 x86 的 sender 推流）：
  python acquire.py --config configs/agv_class_ADC2.yaml \
      --joint trunk_joint_1 --lo -20 --hi 20 --speed 5 \
      --base-dev WM0 --probe-dev WM1 --out sweep_trunk_j1.csv

说明：
  - 角度单位：度（与 robot.get_current_position() 一致）。
  - T2_in_T0 = inv(T0) @ T2（4x4），存成 pos(x,y,z) + quat(qx,qy,qz,qw)。
  - base/probe 的 device 名是 receiver 里的 WM0/WM1/WM2，按实际贴片映射。
  - 注意：robot.get_current_position() 每次会 print（既有行为，无害，CSV 不受影响）。
"""
import argparse
import csv
import json
import sys
import time
from pathlib import Path

import numpy as np

_HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(_HERE.parent / "src"))

from lerobot.model.skeleton import quat_to_rot, rot_to_quat  # noqa: E402
from receiver import PoseReceiver  # noqa: E402  (同目录)


# --------------------------------------------------------------------------- #
# 位姿工具
# --------------------------------------------------------------------------- #

def pose_to_matrix(pos, quat) -> np.ndarray:
    T = np.eye(4)
    T[:3, :3] = quat_to_rot(*quat)
    T[:3, 3] = pos
    return T


def matrix_to_pose(T) -> tuple[np.ndarray, np.ndarray]:
    return T[:3, 3], rot_to_quat(T[:3, :3])


def rel_pose(latest: dict, base_dev: str, probe_dev: str) -> np.ndarray:
    """T2_in_T0 = inv(T0) @ T2。latest[dev] = (ts, seq, pos, quat)。"""
    _, _, p0, q0 = latest[base_dev]
    _, _, p2, q2 = latest[probe_dev]
    return np.linalg.inv(pose_to_matrix(p0, q0)) @ pose_to_matrix(p2, q2)


# --------------------------------------------------------------------------- #
# 机器人控制
# --------------------------------------------------------------------------- #

def move_to(robot, obs_names, targets: dict, tol: float = 1.0, timeout: float = 60.0,
            speed: float = None) -> bool:
    """命令机器人到目标位姿（各关节绝对角，度）。

    speed=None: 满速（每步直接发目标，由 send_action 的 max_relative_joint_move 安全钳位）。
    speed=<度/秒>: 以该速度匀速逼近（每步最多 speed*dt），重关节防惯性抖动。
    """
    dt = 0.05
    t0 = time.monotonic()
    while time.monotonic() - t0 < timeout:
        cur = robot.get_current_position()
        errs = {n: targets[n] - cur[n] for n in obs_names}
        if max(abs(e) for e in errs.values()) <= tol:
            return True
        if speed is None:
            action = {f"{n}.pos": targets[n] for n in obs_names}
        else:
            step = speed * dt
            action = {f"{n}.pos": cur[n] + max(-step, min(step, errs[n])) for n in obs_names}
        robot.send_action(action)
        time.sleep(dt)
    return False


def record_zero_pose(rx: PoseReceiver, base_dev: str, probe_dev: str,
                     duration: float = 3.0):
    """静止平均零位姿 M = T2_in_T0。返回 (pos(3,), quat(4,)) 或 None。"""
    Ts = []
    t0 = time.monotonic()
    while time.monotonic() - t0 < duration:
        while rx.poll(timeout=0.001) is not None:  # 排空队列，取最新
            pass
        latest = rx.get_latest()
        if base_dev in latest and probe_dev in latest:
            Ts.append(rel_pose(latest, base_dev, probe_dev))
    if not Ts:
        return None
    Ts = np.array(Ts)
    pos = Ts[:, :3, 3].mean(axis=0)
    R = Ts[:, :3, :3].mean(axis=0)          # 姿态：旋转矩阵平均后正交化
    U, _, Vt = np.linalg.svd(R)
    quat = rot_to_quat(U @ Vt)
    return pos, quat


def sweep(robot, rx, joint: str, obs_names, neutral: dict,
          lo: float, hi: float, speed: float,
          base_dev: str, probe_dev: str, csv_writer,
          settle: float = 0.5, goto_speed: float = None, chest_dev: str = None):
    """目标关节「相对零位」从 lo 慢扫到 hi，其它锁 neutral，录 (t, θ相对, T2_in_T0)。

    speed      = 慢扫速度（度/秒），记录用。
    goto_speed = 到位/回零的限速（度/秒），None=用 speed；重关节到位想快可设大一点。
    """
    dt = 0.05  # ~20 Hz 控制
    zero = neutral[joint]  # 该关节零位编码器角
    gs = goto_speed if goto_speed is not None else speed

    targets = dict(neutral)
    targets[joint] = zero + lo
    print(f"  到位 lo={lo}°（编码器 {zero + lo:.1f}°）...")
    move_to(robot, obs_names, targets, speed=gs)
    time.sleep(settle)

    print(f"  扫 {lo}° -> {hi}°（相对零位）@ {speed}°/s ...")
    t0 = time.monotonic()
    target = lo
    while target <= hi:
        robot.send_action({f"{n}.pos": (zero + target if n == joint else neutral[n])
                           for n in obs_names})
        theta = robot.get_current_position()[joint] - zero  # 相对角（FK 用这个）
        # 排空接收队列（否则每帧只 poll 一包，缓存滞后→大量冻结）
        while rx.poll(timeout=0.001) is not None:
            pass
        latest = rx.get_latest()
        light = rx.get_light()
        if base_dev in latest and probe_dev in latest:
            T = rel_pose(latest, base_dev, probe_dev)
            pos, quat = matrix_to_pose(T)
            row = [time.monotonic() - t0, theta, *pos, *quat]
            # 独立位姿（诊断遮挡用）：基座/探针/胸口各自在全局系的 pos
            row += list(latest[base_dev][2]) + list(latest[probe_dev][2])
            if chest_dev and chest_dev in latest:
                row += list(latest[chest_dev][2])
            # 遮挡诊断：基座/探针各自看到的 ch0/ch2 光命中数
            row += list(light.get(base_dev, (0, 0))) + list(light.get(probe_dev, (0, 0)))
            csv_writer.writerow(row)
        target += speed * dt
        time.sleep(dt)

    # 回零位：保证下一个关节从同一零位起扫（否则零位漂移、几何不一致）。
    # 用紧容差——近端关节残留 0.1° 就会把远端轴顶偏 ~0.5mm。同样限速，避免重关节甩动。
    print("  回零位 ...")
    move_to(robot, obs_names, neutral, tol=0.1, speed=gs)


# --------------------------------------------------------------------------- #
# main
# --------------------------------------------------------------------------- #

def main():
    ap = argparse.ArgumentParser(description="单关节慢扫 + 录 VIVE 位姿 CSV + 零位姿 M")
    ap.add_argument("--config", required=True, help="机器人 YAML 配置")
    ap.add_argument("--joint", required=True, help="要扫的关节名，如 trunk_joint_1")
    ap.add_argument("--lo", type=float, default=-30.0, help="扫程下限（相对零位，度）")
    ap.add_argument("--hi", type=float, default=30.0, help="扫程上限（相对零位，度）")
    ap.add_argument("--speed", type=float, default=5.0, help="慢扫速度（度/秒）")
    ap.add_argument("--goto-speed", type=float, default=None,
                    help="到位/回零的限速（度/秒），默认=--speed；可设大一点省时间")
    ap.add_argument("--settle", type=float, default=1.0,
                    help="到位后等待稳定时间（秒）；重关节惯性大、到位会抖，可加大到 2~3")
    ap.add_argument("--base-dev", default="WM0", help="基座 tracker 的 device 名")
    ap.add_argument("--probe-dev", default="WM1", help="探针 tracker 的 device 名")
    ap.add_argument("--chest-dev", default=None,
                    help="胸口(躯干) tracker 的 device 名，可选；给了则记它的独立位姿用于遮挡诊断")
    ap.add_argument("--port", type=int, default=12345, help="UDP 端口")
    ap.add_argument("--out", required=True, help="CSV 输出路径")
    ap.add_argument("--m-out", default=None, help="M(零位姿) JSON 输出路径")
    args = ap.parse_args()

    # 机器人
    from lerobot.tasks.config import load_config_from_yaml
    from lerobot.robots import make_robot_from_config
    cfg = load_config_from_yaml(args.config)
    robot = make_robot_from_config(cfg.robot_config)
    robot.connect()

    obs_names = robot.observation_joint_names
    if args.joint not in obs_names:
        sys.exit(f"关节 {args.joint} 不在观测关节 {obs_names}")

    lo, hi = args.lo, args.hi

    # 接收器
    rx = PoseReceiver("0.0.0.0", args.port)
    print(f"监听 UDP :{args.port}")

    # 零位姿：读当前角作为 neutral（用户已摆到 θ=0）
    neutral = robot.get_current_position()
    print(f"中性位姿(θ=0)读自当前角: { {n: round(v, 1) for n, v in neutral.items()} }")
    zero = neutral[args.joint]
    print(f"扫程: {args.joint} 相对零位 [{lo}, {hi}]° "
          f"= 编码器 [{zero + lo:.1f}, {zero + hi:.1f}]° @ {args.speed}°/s")

    # 录 M
    print("录零位姿 M（静止 3s 平均）...")
    m = record_zero_pose(rx, args.base_dev, args.probe_dev, duration=3.0)
    if m is None:
        print("⚠ 未收到 tracker 位姿——检查 x86 sender 是否在推流、device 名对不对")
    else:
        pos, quat = m
        print(f"M = pos {np.round(pos, 3)}  quat {np.round(quat, 4)}")
        if args.m_out:
            with open(args.m_out, "w") as f:
                json.dump({"pos": pos.tolist(), "quat": quat.tolist(),
                           "zero_joint_offsets": {k: float(v) for k, v in neutral.items()}},
                          f, indent=2)
            print(f"M 已写 {args.m_out}")

    # 扫 + 录 CSV
    with open(args.out, "w", newline="") as f:
        w = csv.writer(f)
        header = ["t", "theta", "tx", "ty", "tz", "qx", "qy", "qz", "qw",
                  "b_x", "b_y", "b_z", "p_x", "p_y", "p_z"]
        if args.chest_dev:
            header += ["c_x", "c_y", "c_z"]
        header += ["b_ch0", "b_ch2", "p_ch0", "p_ch2"]  # 遮挡诊断：光命中数
        w.writerow(header)
        goto = args.goto_speed if args.goto_speed is not None else args.speed
        sweep(robot, rx, args.joint, obs_names, neutral, lo, hi, args.speed,
              args.base_dev, args.probe_dev, w, goto_speed=goto,
              chest_dev=args.chest_dev, settle=args.settle)
    print(f"CSV 已写 {args.out}")

    try:
        robot.disconnect()
    except Exception:
        pass


if __name__ == "__main__":
    main()
