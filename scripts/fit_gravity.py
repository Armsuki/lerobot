#!/usr/bin/env python3
"""从采样数据最小二乘辨识 leader 各关节的重力模型 τ = G(θ)。

对每个关节独立拟合：

    τ = A·sin(θ) + B·cos(θ) + C        (θ 为相对自然下垂的角度，转弧度)

其中 A·sin + B·cos = R·sin(θ+φ) 是重力矩的主项（随姿态变化），C 是常数
偏置（θ_zero 处的残余重力 + 摩擦）。用 numpy 最小二乘拟合。

输入：g_json/*.jsonl（collect_gravity_manual.py 的输出，每文件一个关节）。
输出：gravity_coefs.json（供零重力补偿时加载）+ 各关节拟合残差打印。

用法：
    python scripts/fit_gravity.py --dir /path/to/g_json --out gravity_coefs.json
"""

from __future__ import annotations

import argparse
import glob
import json
import os
import sys

import numpy as np


def fit_joint(rows, joint_name):
    """拟合单个关节的 τ = A sin + B cos + C。返回 (coefs dict, rms, 诊断)。"""
    thetas_deg = [r["pose"][joint_name]["theta_deg"] for r in rows]
    taus = [r["pose"][joint_name]["tau"] for r in rows]
    theta_rad = np.radians(np.array(thetas_deg, dtype=float))
    y = np.array(taus, dtype=float)

    # 基函数 [sin, cos, 1]
    X = np.column_stack([np.sin(theta_rad), np.cos(theta_rad), np.ones_like(theta_rad)])
    coef, _, _, _ = np.linalg.lstsq(X, y, rcond=None)
    A, B, C = coef

    pred = X @ coef
    rms = float(np.sqrt(np.mean((pred - y) ** 2)))
    # 幅值和相位
    R = float(np.sqrt(A ** 2 + B ** 2))
    phi_deg = float(np.degrees(np.arctan2(B, A)))

    return {
        "A": float(A), "B": float(B), "C": float(C),
        "amplitude": R, "phase_deg": phi_deg, "rms": rms,
    }, {"thetas_deg": thetas_deg, "taus": taus, "pred": pred.tolist()}


def main(argv=None) -> None:
    p = argparse.ArgumentParser(description=__doc__,
                                formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--dir", default="/root/workspace/dc_dir/g_json",
                   help="采样数据目录（含 g_*.jsonl）")
    p.add_argument("--out", default="gravity_coefs.json",
                   help="输出系数文件路径")
    args = p.parse_args(argv)

    files = sorted(glob.glob(os.path.join(args.dir, "g_*.jsonl")))
    if not files:
        sys.exit(f"[error] 目录 {args.dir} 下没有 g_*.jsonl")

    coefs = {}
    print(f"\n{'关节':<20} {'A':>9} {'B':>9} {'C':>9} {'幅值R':>9} {'相位φ°':>8} {'RMS':>8}")
    print("-" * 78)
    for f in files:
        rows = []
        with open(f) as fh:
            for line in fh:
                line = line.strip()
                if line:
                    rows.append(json.loads(line))
        if not rows:
            print(f"[warn] {os.path.basename(f)} 为空，跳过")
            continue
        joint = rows[0]["joint"]
        c, diag = fit_joint(rows, joint)
        coefs[joint] = c
        print(f"{joint:<20} {c['A']:>9.2f} {c['B']:>9.2f} {c['C']:>9.2f} "
              f"{c['amplitude']:>9.2f} {c['phase_deg']:>8.1f} {c['rms']:>8.2f}")

    with open(args.out, "w") as fh:
        json.dump(coefs, fh, ensure_ascii=False, indent=2)
    print(f"\n已保存 {len(coefs)} 个关节的系数到 {args.out}")

    # 打印残差最大的几个关节（提醒拟合质量差的）
    worst = sorted(coefs.items(), key=lambda kv: -kv[1]["rms"])[:5]
    print("\n残差最大的 5 个关节（RMS 大 = 可能其他关节耦合/摩擦影响大）：")
    for name, c in worst:
        print(f"  {name:<20} RMS={c['rms']:.2f}‰  幅值={c['amplitude']:.1f}‰")


if __name__ == "__main__":
    main()
