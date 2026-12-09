#!/usr/bin/env python3
"""vive_calib/monitor.py — 实时监测 + 2D 俯视图 + 摆放提示。

三个指标 + 一张俯视图：
  1. 【场景稳定性】探针-基座 / 头-基座 距离 + 波动(std)，σ<2cm
  2. 【基站覆盖】每片 tracker 对 ch0/ch2 光计数（滚动 3s 平均，非瞬时）
  3. 【基站夹角】角度仪表 + 两站距离 + 可执行挪动提示
  4. 【俯视图】两基站(0/1) + 三片 tracker(B/C/P) 的水平投影，一眼看几何

用法（x86 sender 已在推流时）：
  python monitor.py --port 12345
"""
import argparse
import sys
import time
from collections import deque
from pathlib import Path

import numpy as np

_HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(_HERE))

from receiver import PoseReceiver  # noqa: E402


def project_horizontal(pts, up):
    """把 3D 点投影到垂直于 up 的水平面，返回 2D 坐标列表。"""
    up = np.asarray(up, dtype=float)
    n = np.linalg.norm(up)
    if n < 1e-6:
        return None
    up = up / n
    ref = np.array([1.0, 0, 0]) if abs(up[0]) < 0.9 else np.array([0.0, 1, 0])
    u1 = np.cross(up, ref)
    u1 /= np.linalg.norm(u1)
    u2 = np.cross(up, u1)
    return [np.array([float(np.dot(p, u1)), float(np.dot(p, u2))]) for p in pts]


def draw_map(lh0, lh1, trackers):
    """俯视图：0/1=两基站，B/C/P=基座/胸口/探针。trackers={label: pos}。"""
    # "up" 用基座→探针（tracker 竖直堆叠），近似物理竖直
    if 'B' in trackers and 'P' in trackers:
        up = np.asarray(trackers['P']) - np.asarray(trackers['B'])
    elif 'B' in trackers and 'C' in trackers:
        up = np.asarray(trackers['C']) - np.asarray(trackers['B'])
    else:
        up = np.array([0.0, 0.0, 1.0])
    pts = [np.asarray(lh0), np.asarray(lh1)] + [np.asarray(p) for p in trackers.values()]
    labels = ['0', '1'] + list(trackers.keys())
    proj = project_horizontal(pts, up)
    if proj is None:
        return "   (投影失败：缺 tracker 位置)"
    xs = [p[0] for p in proj]
    ys = [p[1] for p in proj]
    if max(xs) - min(xs) < 1e-6 and max(ys) - min(ys) < 1e-6:
        return "   (点位重合)"
    W, H = 42, 13
    grid = [[' '] * W for _ in range(H)]
    for (x, y), lbl in zip(proj, labels):
        gx = int((x - min(xs)) / (max(xs) - min(xs) + 1e-9) * (W - 1))
        gy = int((y - min(ys)) / (max(ys) - min(ys) + 1e-9) * (H - 1))
        row = H - 1 - gy
        if 0 <= gx < W and 0 <= row < H and grid[row][gx] == ' ':
            grid[row][gx] = lbl
    lines = [''.join(row).rstrip() for row in grid]
    # 只去首尾空行，保留中间空行（否则间距信息丢失、点全挤在一起）
    while lines and not lines[0].strip():
        lines.pop(0)
    while lines and not lines[-1].strip():
        lines.pop()
    return '\n'.join('   ' + l for l in lines)


def angle_bar(a):
    """40~130° 合格区间可视化，36 字符宽，▲=当前角度。"""
    W = 36
    lo = int(40 / 180 * W)
    hi = int(130 / 180 * W)
    cur = max(0, min(W - 1, int(a / 180 * W)))
    bar = ['█' if lo <= i <= hi else '·' for i in range(W)]
    bar[cur] = '▲'
    return ''.join(bar)


def angle_hint(a):
    if a < 40:
        return "太锐(<40°)：两站太同侧，往左右两侧拉开"
    if a <= 130:
        return "合格(40-130°)，可以扫了"
    return "太开(>130°)：两站太对望/面对面，收到机器人同一侧"


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--port", type=int, default=12345)
    ap.add_argument("--base-dev", default="WM0")
    ap.add_argument("--probe-dev", default="WM1")
    ap.add_argument("--head-dev", default="WM2")
    args = ap.parse_args()

    rx = PoseReceiver("0.0.0.0", args.port)
    print("实时监测中（Ctrl+C 退出）")

    win = 3.0
    hist = {"pb": deque(), "hb": deque()}
    light_hist = {}

    def push_light(dev, ch0, ch2, now):
        if dev not in light_hist:
            light_hist[dev] = {"ch0": deque(), "ch2": deque()}
        light_hist[dev]["ch0"].append((now, ch0))
        light_hist[dev]["ch2"].append((now, ch2))
        for ch in ("ch0", "ch2"):
            dq = light_hist[dev][ch]
            while dq and now - dq[0][0] > win:
                dq.popleft()

    def light_mean(dev, ch):
        dq = light_hist.get(dev, {}).get(ch)
        if not dq:
            return None
        return float(np.mean([c for _, c in dq]))

    try:
        while True:
            while rx.poll(timeout=0.001) is not None:
                pass
            latest = rx.get_latest()
            light = rx.get_light()
            angle = rx.get_angle()
            lh_pos = rx.get_lh_pos()
            now = time.monotonic()

            def dist(a, b):
                return np.linalg.norm(np.array(latest[a][2]) - np.array(latest[b][2]))

            if args.base_dev in latest and args.probe_dev in latest:
                hist["pb"].append((now, dist(args.base_dev, args.probe_dev)))
            if args.base_dev in latest and args.head_dev in latest:
                hist["hb"].append((now, dist(args.base_dev, args.head_dev)))
            for k in hist:
                while hist[k] and now - hist[k][0][0] > win:
                    hist[k].popleft()

            for dev, (ch0, ch2) in light.items():
                push_light(dev, ch0, ch2, now)

            def stat(key):
                vals = [v for _, v in hist[key]]
                if len(vals) < 5:
                    return None, None
                return np.mean(vals), np.std(vals)

            mpb, spb = stat("pb")
            mhb, shb = stat("hb")

            print("\033[2J\033[H")
            print("=== 基站摆放实时监测 ===（边挪边看）")
            print()
            # ① 场景稳定性
            if mpb is None or mhb is None:
                print("  等待位姿数据...")
            else:
                flag = "✅ 稳定" if spb < 0.02 else ("⚠️ 偏抖" if spb < 0.05 else "❌ 漂")
                print(f"  [场景稳定性] 探针-基座={mpb:.2f}m(σ={spb*1e2:.1f}cm)  "
                      f"头-基座={mhb:.2f}m(σ={shb*1e2:.1f}cm) → {flag}")

            # ② 基站覆盖
            print()
            print("  [基站覆盖] 滚动3s平均光计数（持续≈0 才算被挡）")
            for dev, label in [(args.base_dev, "基座"), (args.head_dev, "胸口"),
                               (args.probe_dev, "探针")]:
                c0, c2 = light_mean(dev, "ch0"), light_mean(dev, "ch2")
                if c0 is None and c2 is None:
                    print(f"    {label}({dev}): 无数据")
                    continue
                s0 = f"{c0:.1f}" if (c0 is not None and c0 >= 0.5) else "❌丢"
                s2 = f"{c2:.1f}" if (c2 is not None and c2 >= 0.5) else "❌丢"
                ok = (c0 is not None and c0 >= 0.5) and (c2 is not None and c2 >= 0.5)
                print(f"    {label}({dev}): ch0={s0}  ch2={s2}  {'✅' if ok else '❌ 被挡'}")

            # ③ 基站夹角 + 距离 + 提示
            print()
            angs = [a for a in angle.values() if a is not None and a > 0]
            pos_ok = False
            if angs:
                a = float(np.median(angs))
                pos_ok = 40 <= a <= 130
                # 两站距离（取任一设备带的基站位置）
                d_lh = None
                for lh in lh_pos.values():
                    p0, p1 = np.asarray(lh[0]), np.asarray(lh[1])
                    if np.linalg.norm(p0) > 1e-6 and np.linalg.norm(p1) > 1e-6:
                        d_lh = np.linalg.norm(p1 - p0)
                        break
                dist_txt = f"  两站距离={d_lh:.1f}m" if d_lh else ""
                print(f"  [基站夹角] {a:.0f}°  {angle_bar(a)}{dist_txt}")
                print(f"             {'✅' if pos_ok else '❌'} {angle_hint(a)}")
            else:
                print("  [基站夹角] 未解出（等场景求解器收敛）")

            # ④ 俯视图
            print()
            print("  [俯视图] 0/1=基站  B=基座 C=胸口 P=探针（水平投影）")
            lh_any = None
            for lh in lh_pos.values():
                if np.linalg.norm(lh[0]) > 1e-6:
                    lh_any = lh
                    break
            if lh_any:
                trackers = {}
                for lbl, dev in [('B', args.base_dev), ('C', args.head_dev), ('P', args.probe_dev)]:
                    if dev in latest:
                        trackers[lbl] = latest[dev][2]
                if trackers:
                    print(draw_map(lh_any[0], lh_any[1], trackers))
                else:
                    print("   (等 tracker 位姿)")
            else:
                print("   (等基站位置解出)")

            print()
            print("  目标：σ<2cm；每片 tracker 两站都 ✅；夹角 40-130°（60-90° 最优）")

            time.sleep(0.5)
    except KeyboardInterrupt:
        print("\n退出。")


if __name__ == "__main__":
    main()
