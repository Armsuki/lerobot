#!/usr/bin/env python3
"""vive_calib/assemble.py — 装配全局 PoE Skeleton（阶段 5）。

用法：
  python assemble.py --scan-dir /path/to/scan --out skeleton.json

步骤：
  1. 读 16 个关节的扫描 CSV，位置圆拟合恢复轴；
     j7（腕滚）半径太小，改用「姿态变化取轴」（四元数旋转轴）。
  2. 读 M.json（零位末端 T2_in_T0）。
  3. 组左右两条 Skeleton（trunk 共享），输出 JSON。
  4. 打印左右镜像检查（对称关节轴应平行）。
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
from lerobot.model.skeleton import quat_to_rot  # noqa: E402

# 关节名 -> CSV 文件名（按「可用」列表）。滚转关节 j7 用姿态取轴。
JOINT_FILES = {
    "trunk_joint_1": "sweep_trunk_j1_test.csv",
    "trunk_joint_2": "sweep_trunk_j2_test.csv",
    "left_arm_joint_1": "sweep_left_j1_test.csv",
    "left_arm_joint_2": "sweep_left_j2_test.csv",
    "left_arm_joint_3": "sweep_left_j3_test.csv",
    "left_arm_joint_4": "sweep_left_j4_test.csv",
    "left_arm_joint_5": "sweep_left_j5.csv",
    "left_arm_joint_6": "sweep_left_j6.csv",
    "left_arm_joint_7": "sweep_left_j7.csv",
    "right_arm_joint_1": "sweep_right_j1.csv",
    "right_arm_joint_2": "sweep_right_j2.csv",
    "right_arm_joint_3": "sweep_right_j3.csv",
    "right_arm_joint_4": "sweep_right_j4.csv",
    "right_arm_joint_5": "sweep_right_j5.csv",
    "right_arm_joint_6": "sweep_right_j6.csv",
    "right_arm_joint_7": "sweep_right_j7.csv",
}

# 滚转关节（位置圆天生小，用姿态取轴）
ROLL_JOINTS = {"left_arm_joint_7", "right_arm_joint_7"}


def load_csv(path):
    rows = list(csv.reader(open(path)))
    return np.array([[float(x) for x in r] for r in rows[1:]], dtype=float)


def fit_position_axis(data):
    """位置圆拟合 -> (axis, point, radius, rms)。axis 单位向量。"""
    pos = data[:, 2:5]
    center, normal, radius, rms = fit_circle(pos)
    return np.asarray(normal), np.asarray(center), radius, rms


def fit_orientation_axis(data):
    """姿态变化取旋转轴方向（滚转关节 j7）。返回单位轴向量或 None。"""
    R0 = quat_to_rot(*data[0, 5:9])
    theta0 = data[0, 1]
    axes = []
    for row in data[1:]:
        R = quat_to_rot(*row[5:9])
        R_rel = R @ R0.T
        # 反对称部分的轴向量 = sin(dθ)·ω
        w = np.array([
            R_rel[2, 1] - R_rel[1, 2],
            R_rel[0, 2] - R_rel[2, 0],
            R_rel[1, 0] - R_rel[0, 1],
        ]) / 2.0
        n = np.linalg.norm(w)
        if n < 1e-9:
            continue
        if (row[1] - theta0) < 0:  # 负角度方向翻转，保证所有轴同向
            w = -w
        axes.append(w / n)
    if not axes:
        return None
    avg = np.mean(axes, axis=0)
    return avg / np.linalg.norm(avg)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--scan-dir", required=True)
    ap.add_argument("--out", default="skeleton.json")
    args = ap.parse_args()

    scan = Path(args.scan_dir)
    result = {}
    print("=== 装配全局 PoE Skeleton ===")

    for jname, fname in JOINT_FILES.items():
        fpath = scan / fname
        if not fpath.exists():
            print(f"  ⚠️ 缺文件 {fname}，跳过 {jname}")
            continue
        data = load_csv(fpath)
        axis_p, point, radius, rms = fit_position_axis(data)
        rel = (rms / radius) if radius > 1e-6 else float("inf")

        method = "位置圆"
        axis = axis_p
        if jname in ROLL_JOINTS:
            axis_o = fit_orientation_axis(data)
            if axis_o is not None:
                axis = axis_o
                method = "姿态取轴"

        result[jname] = {
            "axis": [float(x) for x in axis],
            "point": [float(x) for x in point],
            "radius": float(radius),
            "rms_mm": float(rms * 1e3),
            "rel_resid": float(rel),
            "method": method,
        }
        print(f"  {jname:<20} 半径={radius:6.3f}m 残差={rms*1e3:5.2f}mm "
              f"相对残差={rel*100:5.2f}%  轴={np.round(axis,3)} [{method}]")

    # 读 M（左右各用一个，应代表各自零位末端）
    def load_M(prefix):
        mpath = scan / f"M_{prefix}_j1.json"
        if not mpath.exists():
            # 兼容 _test 命名
            cand = list(scan.glob(f"M_{prefix}_j1*.json"))
            if not cand:
                return None
            mpath = cand[0]
        d = json.load(open(mpath))
        return {"pos": d["pos"], "quat": d["quat"], "zero_joint_offsets": d.get("zero_joint_offsets", {})}

    M_left = load_M("left")
    M_right = load_M("right")
    result["M_left"] = M_left
    result["M_right"] = M_right

    # 左右镜像检查
    print("\n=== 左右镜像检查（对称关节轴应平行，点积≈±1）===")
    for i in range(1, 8):
        ln, rn = f"left_arm_joint_{i}", f"right_arm_joint_{i}"
        if ln in result and rn in result:
            a = np.array(result[ln]["axis"])
            b = np.array(result[rn]["axis"])
            dot = abs(float(np.dot(a, b)))
            ang = float(np.degrees(np.arccos(np.clip(dot, 0, 1))))
            print(f"  j{i}: 点积={dot:.3f} 夹角={ang:.1f}°  {'✅' if ang < 10 else '❌ 不平行'}")

    with open(args.out, "w") as f:
        json.dump(result, f, indent=2)
    print(f"\n已输出 {args.out}")


if __name__ == "__main__":
    main()
