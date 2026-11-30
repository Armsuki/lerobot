#!/usr/bin/env python3
"""DH 结构重力模型 + 采样拟合（根治末端姿态耦合）。

用用户手动测量的 DH 参数（α/a/d/θ_zero）构造正向运动学，把每个关节的
重力矩展开成 θ₁~θ₇ 的 sin/cos 线性组合（基函数含末端耦合），再用现有
g_json 采样数据最小二乘拟合质量参数（mass×COM 的组合，无需单独测质量）。

模型（Classic DH，关节 k 绕 Z_k 轴旋转）：
    τ_k = Σ_{j≥k} m_j · (z_k × g) · (p_comj − o_k)
        = Σ_{j≥k} [ m_j · c_kj + b_kj · p_j ]
  - m_j            ：连杆 j 质量（标称，含额定扭矩比例因子，可正可负）
  - p_j = m_j·r_com：连杆 j 质心矩（3 维，在坐标系 {j+1} 里）
  - 每连杆 4 参数 → 每臂 7 连杆 = 28 参数
  - c_kj、b_kj 由 DH 正向运动学决定

用法：
    python scripts/fit_gravity_dh.py --dir /path/to/g_json --out gravity_dh_coefs.json
"""

from __future__ import annotations

import argparse
import glob
import json
import os
import sys

import numpy as np

# DH 参数：每关节 (α°, a_mm, d_mm, θ_zero°)，关节顺序 joint_0(肩)~joint_6(腕)
DH = {
    "left": [
        (90, 0, 0, 1.42),
        (90, 0, 127, -1.45),
        (90, 0, 0, 5.91),
        (90, 0, 186, 7.72),
        (90, 0, 0, -1.66),
        (90, 94, 226, -2.85),
        (90, 0, 0, 4.31),
    ],
    "right": [
        (90, 0, 0, -0.5),
        (90, 0, 127, -1.62),
        (90, 0, 0, -3.65),
        (90, 0, -186, 1.64),
        (90, 0, 0, -1.43),
        (90, 94, -226, -5.24),
        (90, 0, 0, -3.52),
    ],
}

JOINT_NAMES = {
    "left": ["left_arm_joint_%d" % (i + 1) for i in range(7)],
    "right": ["right_arm_joint_%d" % (i + 1) for i in range(7)],
}

GRAVITY = np.array([0.0, 0.0, -9.81])  # 世界坐标重力（竖直向下）


def base_rotation(side):
    """基座 {0} 相对世界的旋转 R0。

    Classic DH：Z_0 = 关节 0 的轴。左臂关节 0 轴 = 水平左[-1,0,0]，
    右臂 = 水平右[+1,0,0]。约定 X_0 = 竖直向上，Y_0 = Z_0 × X_0。
    """
    if side == "left":
        z0 = np.array([-1.0, 0.0, 0.0])   # 水平左
    else:
        z0 = np.array([1.0, 0.0, 0.0])    # 水平右
    x0 = np.array([0.0, 0.0, 1.0])        # 竖直向上（约定）
    y0 = np.cross(z0, x0)
    return np.column_stack([x0, y0, z0])


def dh_transform(alpha_rad, a, d, theta):
    """4x4 Classic DH 变换矩阵。"""
    ca, sa = np.cos(alpha_rad), np.sin(alpha_rad)
    ct, st = np.cos(theta), np.sin(theta)
    return np.array([
        [ct, -st * ca, st * sa, a * ct],
        [st, ct * ca, -ct * sa, a * st],
        [0.0, sa, ca, d],
        [0.0, 0.0, 0.0, 1.0],
    ])


def forward_kinematics(dh, q, R0):
    """正向运动学。

    Returns:
        origins[k]: 坐标系 {k} 原点（世界，m），k=0..7。origins[0]=0。
        z_axes[k]: 坐标系 {k} 的 Z 轴（= 关节 k 的轴，世界单位向量），k=0..6。
        R_list[k]: 坐标系 {k} 的旋转矩阵，k=0..7。
    """
    T = np.eye(4)
    T[:3, :3] = R0
    origins = [np.zeros(3)]
    z_axes = [T[:3, 2].copy()]
    R_list = [T[:3, :3].copy()]

    for i, (alpha_deg, a_mm, d_mm, theta_zero_deg) in enumerate(dh):
        alpha = np.radians(alpha_deg)
        a = a_mm / 1000.0
        d = d_mm / 1000.0
        theta = np.radians(theta_zero_deg) + q[i]
        T = T @ dh_transform(alpha, a, d, theta)
        origins.append(T[:3, 3].copy())
        z_axes.append(T[:3, 2].copy())
        R_list.append(T[:3, :3].copy())

    return origins, z_axes, R_list


def gravity_regressor(dh, q, R0):
    """返回 Phi：(7, 28) 回归矩阵。列 = 每连杆 [m, px, py, pz]。"""
    origins, z_axes, R_list = forward_kinematics(dh, q, R0)
    n = len(dh)
    Phi = np.zeros((n, n * 4))
    for k in range(n):
        z = z_axes[k]                 # 关节 k 的轴
        o = origins[k]                # 关节 k 的原点
        w = np.cross(z, GRAVITY)      # z_k × g
        for j in range(k, n):
            o_next = origins[j + 1]   # 连杆 j 的参考原点（坐标系 {j+1}）
            c = float(np.dot(w, o_next - o))
            b = R_list[j + 1].T @ w
            Phi[k, j * 4 + 0] = c
            Phi[k, j * 4 + 1:j * 4 + 4] = b
    return Phi


def fit_arm(dh, side, samples):
    R0 = base_rotation(side)
    Phi_rows, tau_vec = [], []
    for q, tau in samples:
        Phi_rows.append(gravity_regressor(dh, np.array(q), R0))
        tau_vec.extend(tau)
    Phi = np.vstack(Phi_rows)
    y = np.array(tau_vec)
    params, *_ = np.linalg.lstsq(Phi, y, rcond=None)
    pred = Phi @ params
    rms = float(np.sqrt(np.mean((pred - y) ** 2)))
    return params, rms, pred, y


def main(argv=None) -> None:
    p = argparse.ArgumentParser(description=__doc__,
                                formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--dir", default="/root/workspace/dc_dir/g_json")
    p.add_argument("--combo", default="/root/workspace/dc_dir/gravity_combo.jsonl",
                   help="组合采样数据（collect_gravity_combo.py 输出），可为空")
    p.add_argument("--full-left", default="/root/workspace/dc_dir/gravity_full_left.jsonl",
                   help="左臂完整采样（collect_gravity_full.py 输出，到限位+组合）")
    p.add_argument("--full-right", default="/root/workspace/dc_dir/gravity_full_right.jsonl",
                   help="右臂完整采样（collect_gravity_full.py 输出，到限位+组合）")
    p.add_argument("--out", default="gravity_dh_coefs.json")
    args = p.parse_args(argv)

    all_coefs = {}
    for side in ("left", "right"):
        names = JOINT_NAMES[side]
        def _load(path, side_filter=None):
            """读 jsonl，返回 (q, tau) 列表。side_filter='left'/'right' 时只读该臂的组合点。"""
            out = []
            if not path or not os.path.exists(path):
                return out
            with open(path) as fh:
                for line in fh:
                    line = line.strip()
                    if not line:
                        continue
                    row = json.loads(line)
                    if "pose" not in row:
                        continue
                    if side_filter is not None and "combo" in row:
                        # 组合数据：只读属于该臂的组合点（combo 的 key 带 left/right 前缀）
                        if not any(k.startswith(side_filter) for k in row["combo"]):
                            continue
                    q = [np.radians(row["pose"][n]["theta_deg"]) for n in names]
                    tau = [row["pose"][n]["tau"] for n in names]
                    out.append((q, tau))
            return out

        # 优先读完整采样（到限位 + 承重关节组合）；不存在则回退旧数据
        full_file = args.full_left if side == "left" else args.full_right
        samples = _load(full_file, side_filter=side)
        if not samples:
            for i in range(7):
                f = os.path.join(args.dir, "g_%s%d.jsonl" % ("l" if side == "left" else "r", i + 1))
                samples += _load(f)
            samples += _load(args.combo, side_filter=side)

        if len(samples) < 28:
            print(f"[warn] {side} 只有 {len(samples)} 个采样点，不足以拟合 28 参数")
            continue

        params, rms, pred, y = fit_arm(DH[side], side, samples)
        print(f"\n{'=' * 64}")
        print(f"{side} 臂：{len(samples)} 采样点，RMS = {rms:.2f}‰")
        print("质量参数（每连杆 [m, px, py, pz]，单位=标称/千分比）：")
        for j in range(7):
            m = params[j * 4 + 0]
            px, py, pz = params[j * 4 + 1], params[j * 4 + 2], params[j * 4 + 3]
            print(f"  连杆{j} ({names[j]}之后): m={m:+.2f}  p=({px:+.2f}, {py:+.2f}, {pz:+.2f})")

        # 自然下垂验证：q=0 时重力矩应≈0
        Phi0 = gravity_regressor(DH[side], np.zeros(7), base_rotation(side))
        tau0 = Phi0 @ params
        print(f"  自然下垂(q=0)重力矩 = {np.round(tau0, 1)}（应接近 0）")

        all_coefs[side] = {"params": params.tolist(), "rms": rms}

    if all_coefs:
        with open(args.out, "w") as fh:
            json.dump(all_coefs, fh, ensure_ascii=False, indent=2)
        print(f"\n已保存到 {args.out}")


if __name__ == "__main__":
    main()
