#!/usr/bin/env python3
"""vive_calib/monitor.py — 实时监测跟踪质量，直观调基站位置/角度。

边挪基站边看这个，两个指标直接告诉你摆得好不好：

  1. 【场景稳定性】探针-基座 / 头-基座 距离 + 波动(std)
      距离应该稳定在 ~1m、波动 <2cm。
      如果一挪基站距离就跳 >5cm = 这个角度场景解错了（太近/退化），换角度。
  2. 【基站覆盖】各 tracker 对两台基站的光计数(ch0/ch2)
      两台都应该 >0；某台掉到 0 = 那台被挡。

用法（x86 的 sender 已在推流时）：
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
    print(f"实时监测中（Ctrl+C 退出）—— 边挪基站边看下方两个指标")

    # 滚动窗口（最近 ~3 秒）用于算距离稳定性；须大于 5 个采样点（sleep 0.5s × 6）
    win = 3.0
    hist = {"pb": deque(), "hb": deque()}

    try:
        while True:
            # 排空队列拿最新
            while rx.poll(timeout=0.001) is not None:
                pass
            latest = rx.get_latest()
            light = rx.get_light()
            now = time.monotonic()

            def dist(a, b):
                return np.linalg.norm(np.array(latest[a][2]) - np.array(latest[b][2]))

            if args.base_dev in latest and args.probe_dev in latest:
                d_pb = dist(args.base_dev, args.probe_dev)
                hist["pb"].append((now, d_pb))
            if args.base_dev in latest and args.head_dev in latest:
                d_hb = dist(args.base_dev, args.head_dev)
                hist["hb"].append((now, d_hb))

            # 清掉过期数据
            for k in hist:
                while hist[k] and now - hist[k][0][0] > win:
                    hist[k].popleft()

            def stat(key):
                vals = [v for _, v in hist[key]]
                if len(vals) < 5:
                    return None, None
                return np.mean(vals), np.std(vals)

            mpb, spb = stat("pb")
            mhb, shb = stat("hb")

            # 光计数
            def lc(dev):
                if dev in light:
                    return light[dev]
                return (None, None)

            p0, p2 = lc(args.probe_dev)
            b0, b2 = lc(args.base_dev)

            # 判定
            scene_ok = (mpb is not None and spb < 0.02)
            cov_ok = (p0 is not None and p0 > 0 and p2 is not None and p2 > 0
                      and b0 is not None and b0 > 0 and b2 is not None and b2 > 0)

            print("\033[2J\033[H")  # 清屏
            print("=== 基站摆放实时监测 ===（边挪边看）")
            print()
            if mpb is None or mhb is None:
                print("  等待位姿数据...")
            else:
                flag = "✅ 稳定" if spb < 0.02 else ("⚠️ 偏抖" if spb < 0.05 else "❌ 漂")
                print(f"  [场景稳定性] 探针-基座={mpb:.2f}m(σ={spb*1e2:.1f}cm)  "
                      f"头-基座={mhb:.2f}m(σ={shb*1e2:.1f}cm)  → {flag}")
                if spb >= 0.05:
                    print("      ⚠️ 距离在漂 = 这个基站角度场景解错了（太近/退化），拉大角度")
            print()
            if cov_ok:
                print(f"  [基站覆盖]  探针 ch0={p0} ch2={p2}  基座 ch0={b0} ch2={b2}  → ✅ 两台都看到")
            else:
                print(f"  [基站覆盖]  探针 ch0={p0} ch2={p2}  基座 ch0={b0} ch2={b2}  → "
                      f"{'❌ 有台被挡' if p0 == 0 or p2 == 0 or b0 == 0 or b2 == 0 else '⚠️ 数据不足'}")
            print()
            print("  目标：距离稳定 ~1m、σ<2cm；ch0/ch2 都 >0")
            print("  基站角度从 tracker 看应 ~60-90°（对角），别同侧、别太近")

            time.sleep(0.5)
    except KeyboardInterrupt:
        print("\n退出。")


if __name__ == "__main__":
    main()
