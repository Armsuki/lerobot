#!/usr/bin/env python3
"""vive_calib/verify_scan.py — 重扫验收：扫一个关节立刻验，合格再扫下一个。

左臂 7 关节已确认干净，把它的半径 + 轴方向当"参照"。右臂靠镜像（左右对称）验，
躯干没有镜像，靠"两个速度扫、半径/轴要一致"验。

右臂（单 CSV，比左臂镜像）：
  python verify_scan.py --csv scan3/sweep_right_j1.csv --joint right_j1
  通过标准：半径倍数 0.85~1.15 且 轴与左臂镜像夹角 <10° 且 零位自洽比≈1.00

躯干（两 CSV，两个速度比一致性）：
  python verify_scan.py --csv scan3/sweep_trunk_j1.csv --csv2 scan3/sweep_trunk_j1_b.csv --joint trunk_j1
  通过标准：两速度半径差 <5% 且 轴夹角 <10° 且 零位自洽比≈1.00

零位自洽比 = dist(M.pos, 圆心)/半径，应≈1.00。>2% 偏离 = 录 M 那次场景瞬态
（j3 base 曾因此 44mm 漂，但半径/轴都正常，单看这两项抓不住）。σ 验不出的拉伸、
M 瞬态，这里用绝对值比，都能抓。
"""
import argparse
import csv
import json
import sys
from pathlib import Path

import numpy as np

_HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(_HERE))

from circle_fit import fit_circle  # noqa: E402


# 左臂参照（已从 scan2 确认：半径跨速度 0.1~2.4%、相邻轴正交 89.5~89.9°）
LEFT_REF = {
    "j1": (0.555, np.array([-0.003, -0.145,  0.989])),
    "j2": (1.050, np.array([-1.000, -0.014, -0.014])),
    "j3": (0.600, np.array([-0.006, -0.109,  0.994])),
    "j4": (0.798, np.array([ 1.000,  0.025,  0.005])),
    "j5": (0.528, np.array([-0.004, -0.257,  0.966])),
    "j6": (0.604, np.array([-0.997, -0.077, -0.018])),
    "j7": (0.565, np.array([-0.009, -0.121,  0.993])),
}

# 躯干参照（轴方向跨版本一致时的那组；半径只作量级参考，真正靠两速度一致性）
TRUNK_REF_AXIS = {
    "trunk_j1": np.array([-1.0, -0.012, 0.002]),
}


def mirror(axis: np.ndarray) -> np.ndarray:
    """左/右对称：矢状面 z=0 反射，[x,y,z] -> [x,y,-z]。"""
    m = np.array(axis, dtype=float)
    m[2] = -m[2]
    return m


def fit(csv_path: str):
    rows = list(csv.reader(open(csv_path)))
    data = np.array([[float(x) for x in r] for r in rows[1:]], dtype=float)
    if data.shape[0] < 5:
        return None, None, None, None
    center, normal, radius, rms = fit_circle(data[:, 2:5])
    return np.asarray(center), np.asarray(normal), float(radius), float(rms * 1e3)


def angle(a, b):
    return float(np.degrees(np.arccos(np.clip(abs(float(np.dot(a, b))), 0, 1))))


def m_consistency(csv_path, center, radius):
    """零位自洽比 = dist(M.pos, 圆心)/半径，应≈1.00。返回 (ratio, 偏移mm, 是否合格)。"""
    mpath = Path(csv_path).with_name(
        Path(csv_path).name.replace("sweep_", "M_").replace(".csv", ".json"))
    if not mpath.exists():
        return None, None, False
    d = json.load(open(mpath))
    Mt = np.asarray(d["pos"])
    dist = np.linalg.norm(Mt - center)
    ratio = dist / radius
    offset_mm = (dist - radius) * 1e3
    ok = abs(ratio - 1.0) <= 0.02
    return ratio, offset_mm, ok


def frame_update_interval(csv_path):
    """帧更新间隔：相邻帧位置移动的间隔（帧数）。中位≈1=每帧都新；>1=射频丢帧。

    正常步长 ~1.5mm（位置 4 位小数≈0.1mm 分辨率），所以用 >1e-6 判"动了"。
    丢帧时 acquire 会读到上一帧旧位姿（位置不动、θ 在走），间隔就 >1。
    """
    rows = list(csv.reader(open(csv_path)))
    data = np.array([[float(x) for x in r] for r in rows[1:]], dtype=float)
    if data.shape[0] < 5:
        return None
    dP = np.linalg.norm(np.diff(data[:, 2:5], axis=0), axis=1)
    idx = np.where(dP > 1e-6)[0]
    if len(idx) < 2:
        return None
    return float(np.median(np.diff(idx)))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--csv", required=True, help="刚扫的 CSV")
    ap.add_argument("--csv2", default=None, help="躯干第二个速度的 CSV（可选）")
    ap.add_argument("--joint", required=True, help="right_j1..j7 / trunk_j1..j2")
    args = ap.parse_args()

    center1, axis1, r1, rms1 = fit(args.csv)
    if axis1 is None:
        sys.exit("❌ CSV 点太少，扫描失败？")

    if args.joint.startswith("right_"):
        j = args.joint.split("_")[1]  # j1..j7
        lr, la = LEFT_REF[j]
        target = mirror(la)
        ratio = r1 / lr
        ang = angle(axis1, target)
        ok_radius = 0.85 <= ratio <= 1.15
        ok_axis = ang < 10.0
        mratio, moff, ok_m = m_consistency(args.csv, center1, r1)
        print(f"[{args.joint}] 半径={r1:.3f}m 左臂参照={lr:.3f}m 倍数={ratio:.2f}x "
              f"{'✅' if ok_radius else '❌'}")
        print(f"            轴={np.round(axis1, 3)}  期望(左镜像)={np.round(target, 3)} "
              f"夹角={ang:.1f}° {'✅' if ok_axis else '❌'}")
        if mratio is not None:
            print(f"            零位自洽比={mratio:.3f} (偏移{moff:+.1f}mm) "
                  f"{'✅' if ok_m else '❌'}   # 偏离>2% = 录M时场景瞬态，重扫")
        gap = frame_update_interval(args.csv)
        if gap is not None:
            print(f"            帧更新间隔中位={gap:.1f} 帧 "
                  f"{'✅ 每帧都新' if gap <= 1.5 else '⚠️ 有丢帧(查 dongle 距离/干扰)'}")
        if ok_radius and ok_axis and ok_m:
            print("✅ 合格，收。扫下一个。")
        else:
            print("❌ 不合格：调基站（对角、拉大角度、两站都别被挡）后重扫本关节。")
        return 0 if (ok_radius and ok_axis and ok_m) else 1

    elif args.joint.startswith("trunk_"):
        if not args.csv2:
            sys.exit("❌ 躯干没镜像，需 --csv2 给第二个速度的 CSV 做一致性检查。")
        center2, axis2, r2, rms2 = fit(args.csv2)
        dr = abs(r1 - r2) / max(r1, r2) * 100
        ang = angle(axis1, axis2)
        ok_r = dr < 5.0
        ok_a = ang < 10.0
        m1 = m_consistency(args.csv, center1, r1)
        m2 = m_consistency(args.csv2, center2, r2)
        ok_m = m1[2] and m2[2]
        print(f"[{args.joint}] 两速度半径 {r1:.3f} vs {r2:.3f} 差={dr:.1f}% "
              f"{'✅' if ok_r else '❌'}")
        print(f"            两速度轴夹角={ang:.1f}° {'✅' if ok_a else '❌'}")
        for label, (mratio, moff, ok) in [("速度1", m1), ("速度2", m2)]:
            if mratio is not None:
                print(f"            {label} 零位自洽比={mratio:.3f} (偏移{moff:+.1f}mm) "
                      f"{'✅' if ok else '❌'}")
        gap = frame_update_interval(args.csv)
        if gap is not None:
            print(f"            帧更新间隔中位={gap:.1f} 帧 "
                  f"{'✅ 每帧都新' if gap <= 1.5 else '⚠️ 有丢帧(查 dongle 距离/干扰)'}")
        if args.joint in TRUNK_REF_AXIS:
            ref_a = angle(axis1, TRUNK_REF_AXIS[args.joint])
            print(f"            相对历史轴方向夹角={ref_a:.1f}°（参考，非硬门槛）")
        if ok_r and ok_a and ok_m:
            print("✅ 合格，收。扫下一个。")
        else:
            print("❌ 不合格：场景畸变，调基站后重扫本关节。")
        return 0 if (ok_r and ok_a and ok_m) else 1

    sys.exit(f"❌ 未知关节 {args.joint}")


if __name__ == "__main__":
    sys.exit(main())
