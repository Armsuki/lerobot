#!/usr/bin/env python3
"""vive_calib/fk_verify.py — 全局 PoE 正运动学验证（第二道闸）。

只验位置，不验姿态：Vive tracker 的姿态是 IMU 框架，带 ~90° 固定偏移（实测
位置圆轴 ≈ z 而姿态旋转轴 ≈ y，夹角 ~80°，但旋转角与 θ 吻合），系统性不可用。
位置（lighthouse 三角化）才可靠，所以本脚本只比位置。

两种模式：
  single  单关节扫自检：每个 sweep 用 FK 复现位置，量化误差。
          —— 抓轴符号/圆心/拟合错误。现在就能跑（scan2 左臂）。
  multi   多关节随机位姿：读 record_multi_joint.py 的 multi_joint.csv，
          FK(θ) vs 实测位置，抓轴顺序/零位漂移/耦合错误。

用法：
  python fk_verify.py --mode single --scan-dir ../scan2
  python fk_verify.py --mode multi --scan-dir ../scan2 --csv ../scan3/multi_joint.csv \
      --chain left_arm_joint_1,left_arm_joint_2,...,left_arm_joint_7

指标：中位（抗遮挡离群）<5mm 合格；p90/max 用来盯遮挡帧和零位漂移。
"""
import argparse
import csv
import json
import sys
from pathlib import Path

import numpy as np

_HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(_HERE.parent / "src"))

from circle_fit import fit_circle  # noqa: E402
from lerobot.model.skeleton import quat_to_rot, screw_transform  # noqa: E402

# 左臂「可用」文件（scan2 里速度一致、正交干净的那组）
LEFT_JOINTS = [
    ("left_arm_joint_1", "left_j1_s3"),
    ("left_arm_joint_2", "left_j2"),
    ("left_arm_joint_3", "left_j3_s3"),
    ("left_arm_joint_4", "left_j4"),
    ("left_arm_joint_5", "left_j5"),
    ("left_arm_joint_6", "left_j6"),
    ("left_arm_joint_7", "left_j7"),
]


def load_sweep(path):
    rows = list(csv.reader(open(path)))
    return np.array([[float(x) for x in r] for r in rows[1:]], dtype=float)


def fit_axis(data):
    """位置圆拟合 -> (axis, point)。0.5m 延长杆下 j7 位置圆也够大，全部用位置圆。"""
    pos = data[:, 2:5]
    center, normal, radius, rms = fit_circle(pos)
    return np.asarray(normal), np.asarray(center), float(radius)


def load_M(path):
    d = json.load(open(path))
    return np.asarray(d["pos"]), np.asarray(d["quat"])


def single_mode(scan_dir):
    print("=== 单关节 FK 自检（只验位置，姿态不可用）===\n")
    print(f"{'关节':<20} {'半径':>6} {'位置中位mm':>9} {'位置p90mm':>9} {'位置maxmm':>9}")
    all_ok = True
    for jname, csvname in LEFT_JOINTS:
        data = load_sweep(scan_dir / f"sweep_{csvname}.csv")
        axis, point, radius = fit_axis(data)
        Mpos, Mquat = load_M(scan_dir / f"M_{csvname}.json")
        M = np.eye(4)
        M[:3, :3] = quat_to_rot(*Mquat)
        M[:3, 3] = Mpos

        pe = []
        for row in data:
            T = screw_transform(axis, point, np.deg2rad(row[1])) @ M
            pe.append(np.linalg.norm(T[:3, 3] - row[2:5]))
        pe = np.array(pe)
        med, p90, mx = np.median(pe), np.percentile(pe, 90), pe.max()
        ok = med < 0.005
        all_ok &= ok
        flag = "✅" if ok else "❌"
        print(f"{jname:<20} {radius:6.3f} {med*1e3:8.1f} {p90*1e3:9.1f} {mx*1e3:9.1f} {flag}")
        if not ok:
            print(f"    ⚠️ 中位 {med*1e3:.1f}mm 超合格线——多半是零位漂移(该关节 M 与圆不自洽)，重扫时停稳")
    print("\n" + ("✅ 左臂 7 关节单关节位置 FK 全过" if all_ok else "❌ 有关节没过，见上"))
    return 0 if all_ok else 1


def multi_mode(scan_dir, csv_path, chain):
    chain = [c.strip() for c in chain.split(",")]
    joints = []
    for jname in chain:
        if jname.startswith("left_arm"):
            csvname = dict(LEFT_JOINTS).get(jname)
            if csvname is None:
                sys.exit(f"未知左臂关节 {jname}")
        elif jname.startswith("trunk"):
            csvname = jname.replace("trunk_joint_", "trunk_j")  # 待重扫后修正
        else:
            sys.exit(f"未知链关节 {jname}")
        data = load_sweep(scan_dir / f"sweep_{csvname}.csv")
        axis, point, _ = fit_axis(data)
        joints.append((jname, axis, point))
    Mpos, Mquat = load_M(scan_dir / f"M_{dict(LEFT_JOINTS)['left_arm_joint_1']}.json")

    rows = list(csv.reader(open(csv_path)))
    header, data = rows[0], rows[1:]
    ang_idx = [header.index(j) for j in chain]  # 角度列（第 0 列是 pose_id）

    pe = []
    for r in data:
        r = [float(x) for x in r]
        thetas = [r[i] for i in ang_idx]
        T = np.eye(4)
        T[:3, :3] = quat_to_rot(*Mquat)
        T[:3, 3] = Mpos
        for (_, axis, point), th in zip(joints, thetas):
            T = screw_transform(axis, point, np.deg2rad(th)) @ T
        pe.append(np.linalg.norm(T[:3, 3] - r[-7:-4]))
    pe = np.array(pe)
    med, p90, mx = np.median(pe), np.percentile(pe, 90), pe.max()
    print("=== 多关节 FK 验证（位置）===")
    print(f"  位姿数={len(pe)}  链={chain}")
    print(f"  位置误差  中位={med*1e3:.2f}mm  p90={p90*1e3:.2f}mm  max={mx*1e3:.2f}mm  "
          f"{'✅' if med < 0.005 else '❌'}")
    return 0 if med < 0.005 else 1


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--mode", choices=["single", "multi"], required=True)
    ap.add_argument("--scan-dir", required=True)
    ap.add_argument("--csv", default=None, help="multi 模式：multi_joint.csv")
    ap.add_argument("--chain", default=None, help="multi 模式：逗号分隔链关节名")
    args = ap.parse_args()

    scan_dir = Path(args.scan_dir)
    if args.mode == "single":
        return single_mode(scan_dir)
    else:
        if not args.csv or not args.chain:
            sys.exit("multi 模式需要 --csv 和 --chain")
        return multi_mode(scan_dir, Path(args.csv), args.chain)


if __name__ == "__main__":
    sys.exit(main())
