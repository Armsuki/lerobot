#!/usr/bin/env python3
"""vive_calib/monitor.py — 实时监测跟踪质量，直观调基站位置/角度。

三个指标：
  1. 【场景稳定性】探针-基座 / 头-基座 距离 + 波动(std)，σ<2cm
  2. 【基站覆盖】每片 tracker 对 ch0/ch2 的光计数（滚动 3s 平均，非瞬时）
     —— 瞬时闪 0 会被平均掉，只有"持续几秒 0"才算真被挡
  3. 【基站夹角】从 tracker 看两基站夹角（应 ~60-90°，太锐易拉伸、太开必丢站）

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


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--port", type=int, default=12345)
    ap.add_argument("--base-dev", default="WM0")
    ap.add_argument("--probe-dev", default="WM2")
    ap.add_argument("--head-dev", default="WM1")
    args = ap.parse_args()

    rx = PoseReceiver("0.0.0.0", args.port)
    print(f"实时监测中（Ctrl+C 退出）—— 边挪基站边看下方指标")

    win = 3.0
    hist = {"pb": deque(), "hb": deque()}     # 距离滚动窗口
    light_hist = {}                            # dev -> {ch: deque[(t, count)]}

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
                if spb >= 0.05:
                    print("      ⚠️ 距离在漂 = 这个角度场景解错了，拉大角度")

            # ② 基站覆盖（滚动平均，逐片 tracker 逐台站）
            print()
            print("  [基站覆盖] 滚动3s平均光计数（持续≈0 才算被挡，瞬时闪 0 不计）")
            for dev, label in [(args.base_dev, "基座"), (args.head_dev, "胸口"),
                               (args.probe_dev, "探针")]:
                c0, c2 = light_mean(dev, "ch0"), light_mean(dev, "ch2")
                if c0 is None and c2 is None:
                    print(f"    {label}({dev}): 无数据")
                    continue
                s0 = f"{c0:.1f}" if (c0 is not None and c0 >= 0.5) else "❌丢"
                s2 = f"{c2:.1f}" if (c2 is not None and c2 >= 0.5) else "❌丢"
                ok = (c0 is not None and c0 >= 0.5) and (c2 is not None and c2 >= 0.5)
                print(f"    {label}({dev}): ch0={s0}  ch2={s2}  {'✅' if ok else '❌ 被挡/没扫到'}")

            # ③ 基站夹角
            print()
            angs = [a for a in angle.values() if a is not None and a > 0]
            if angs:
                a = float(np.median(angs))
                ok_a = 40 <= a <= 130
                print(f"  [基站夹角] 从 tracker 看两站 ≈ {a:.0f}°  "
                      f"{'✅ 合格' if ok_a else '⚠️ 太锐(<40°易拉伸) / 太开(>130°必丢站)'}")
            else:
                print("  [基站夹角] 未解出（等场景求解器收敛）")

            print()
            print("  目标：距离 σ<2cm；每片 tracker 两站都 ✅；夹角 60-90°（40-130° 可接受）")
            print("  ⚠️ 夹角太锐→三角退化拉伸；太开→tracker 背后无传感器必丢站")

            time.sleep(0.5)
    except KeyboardInterrupt:
        print("\n退出。")


if __name__ == "__main__":
    main()
