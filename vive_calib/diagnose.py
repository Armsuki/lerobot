#!/usr/bin/env python3
"""vive_calib/diagnose.py — 单次扫描 CSV 的遮挡/质量诊断（离线自跑）。

用法：
  python diagnose.py sweep_xxx.csv

自动报告：
  1. 场景健康 —— 三片 tracker 相对距离是否物理合理（>3m = 场景坏了）
  2. 圆拟合残差 —— 是否达标（<2mm）
  3. 各 tracker 跳变/冻结 —— 定位谁被挡（基座是锚点，一跳全错）
  4. 残差随 θ 分段 —— 定位哪个角度段误差最大
  5. 诊断总结
"""
import csv
import sys

import numpy as np

from circle_fit import fit_circle


def load(path):
    with open(path) as f:
        rows = list(csv.reader(f))
    hdr = rows[0]
    data = np.array([[float(x) for x in r] for r in rows[1:]], dtype=float)
    return hdr, data


def main():
    if len(sys.argv) < 2:
        print("用法: python diagnose.py sweep_xxx.csv")
        sys.exit(1)

    path = sys.argv[1]
    hdr, data = load(path)

    print(f"=== 扫描诊断: {path} ===")
    if len(data) == 0:
        print("❌ 空 CSV（0 行）——采集没记到数据。")
        print("   排查：① --base-dev/--probe-dev 的 WM 名对不对（重启 sender 会变）")
        print("         ② --lo 是否 < --hi（顺序反了 while 循环不跑）")
        print("         ③ sender 是否在推流、tracker 是否在跟踪")
        return

    t, theta = data[:, 0], data[:, 1]
    pos = data[:, 2:5]
    print(f"点数 {len(data)}  θ范围 [{theta.min():.1f},{theta.max():.1f}]°  时长 {t.max()-t.min():.1f}s")

    # ---- 1. 场景健康 ----
    B = P = C = None
    scene_ok = True
    if len(hdr) >= 18:
        B, P, C = data[:, 9:12], data[:, 12:15], data[:, 15:18]
        dpb = np.linalg.norm(P[0] - B[0])
        dhb = np.linalg.norm(C[0] - B[0])
        scene_ok = max(dpb, dhb) < 3.0
        tag = "✅ 正常" if scene_ok else "❌ 异常(>3m=场景坏了)"
        print(f"\n[场景健康] 探针-基座={dpb:.2f}m 头-基座={dhb:.2f}m  {tag}")
        if not scene_ok:
            print("           → 重跑 sender，保证 tracker 同时看到两台基站，等距离回到 ~1m")
    else:
        print("\n[场景健康] CSV 无 b/p/c 列（旧格式），跳过")

    # ---- 2. 圆拟合 ----
    c, n, r, rms = fit_circle(pos)
    resid = np.linalg.norm(pos - c, axis=1) - r
    rms_mm = rms * 1e3
    arc_rad = np.deg2rad(theta.max() - theta.min())
    rel_resid = (rms / r) if r > 1e-6 else float('inf')   # 相对残差 = 残差/半径
    axis_err_deg = np.degrees(rel_resid / arc_rad) if arc_rad > 1e-6 else float('inf')  # 轴方向误差估计
    print(f"\n[圆拟合] 半径={r:.4f}m 残差RMS={rms_mm:.2f}mm 轴={np.round(n, 4)}")
    print(f"         相对残差={rel_resid*100:.2f}%  轴方向误差(估)={axis_err_deg:.3f}°")
    ok_rel = rel_resid < 0.005
    ok_abs = rms_mm < 2.0
    ok = ok_rel and ok_abs
    print(f"         合格判定: 相对残差{'✅' if ok_rel else '❌'}(<0.5%) 残差{'✅' if ok_abs else '❌'}(<2mm)  →  {'✅ 合格' if ok else '❌ 不合格'}")
    if r < 0.1 and not ok_rel:
        print("          ⚠️ 半径<0.1m（腕部/近端关节可能正常），但相对残差超标=圆太小、轴不可信")

    # ---- 3. 各 tracker 跳变/冻结 ----
    worst = None
    if B is not None:
        print("\n[各tracker跳变]  (定位谁被挡)")
        for name, X in [("基座(锚点)", B), ("探针", P), ("头", C)]:
            d = np.linalg.norm(np.diff(X, axis=0), axis=1)
            nj = int((d > 5e-3).sum())
            nf = int((d < 1e-5).sum())
            print(f"  {name}: >5mm跳变 {nj:3d} 次, max {d.max()*1e3:6.1f}mm, 冻结 {nf}")
            if worst is None or nj > worst[1]:
                worst = (name, nj)

    # ---- 4. 残差随 θ ----
    print("\n[残差随θ分段]  (定位哪个角度误差大)")
    edges = np.linspace(theta.min(), theta.max(), 9)
    segs = []
    for i in range(8):
        m = (theta >= edges[i]) & (theta < edges[i + 1])
        if m.sum() > 0:
            rms_seg = np.sqrt(np.mean(resid[m] ** 2)) * 1e3
            segs.append((edges[i], edges[i + 1], rms_seg))
            print(f"  θ[{edges[i]:6.1f},{edges[i+1]:6.1f}]°: RMS={rms_seg:6.2f}mm")

    # ---- 4.5 基站信号诊断（哪台基站扫到哪个角度被挡）----
    light_idx = {name: i for i, name in enumerate(hdr)
                 if name in ("b_ch0", "b_ch2", "p_ch0", "p_ch2")}
    if light_idx:
        print("\n[基站信号诊断]  (ch0/ch2 = 两台基站；某段某台掉到≈0 = 那台基站被挡)")
        for tag, prefix in [("基座", "b"), ("探针", "p")]:
            k0, k2 = f"{prefix}_ch0", f"{prefix}_ch2"
            if k0 in light_idx and k2 in light_idx:
                c0 = data[:, light_idx[k0]]
                c2 = data[:, light_idx[k2]]
                print(f"  {tag}: 全程 ch0 均值 {c0.mean():.2f}, ch2 均值 {c2.mean():.2f}")
                if c0.mean() < 0.01 and c2.mean() < 0.01:
                    print("    ⚠️ 两台都≈0：光计数没工作（sender sync 回调没生效）")
                    continue
                flags = []
                for i in range(8):
                    m = (theta >= edges[i]) & (theta < edges[i + 1])
                    if m.sum() == 0:
                        continue
                    m0, m2 = c0[m].mean(), c2[m].mean()
                    if m2 > 0.3 and m0 < 0.25 * m2:
                        flags.append(f"θ[{edges[i]:.0f},{edges[i+1]:.0f}] ch0被挡")
                    elif m0 > 0.3 and m2 < 0.25 * m0:
                        flags.append(f"θ[{edges[i]:.0f},{edges[i+1]:.0f}] ch2被挡")
                print("    " + ("; ".join(flags) if flags else "（全程两台都正常）"))

    # ---- 5. θ 平滑性（区分机器人 vs tracker）----
    dth = np.diff(theta)
    print(f"\n[θ平滑性] 步长均值={dth.mean():.3f}° 负步长={(dth < -0.5).sum()}次  "
          f"停住={(np.abs(dth) < 0.02).sum()}次  （θ平滑=机器人没问题，遮挡在tracker侧）")

    # ---- 6. 总结 ----
    print("\n[诊断总结]")
    if not scene_ok:
        print("  ❌ 场景坏了：tracker 距离 >3m，先重跑 sender 修场景，再谈遮挡")
    if not ok:
        if not ok_rel:
            print(f"  ❌ 相对残差 {rel_resid*100:.2f}% 超标(>0.5%)——轴误差~{axis_err_deg:.2f}°，圆太小或噪声大")
        if not ok_abs:
            print(f"  ❌ 残差 {rms_mm:.1f}mm 超标(>2mm)")
        if worst and worst[1] > 5:
            extra = "（它是锚点，一跳全错，优先解决）" if "基座" in worst[0] else ""
            print(f"  → 遮挡最严重: {worst[0]}（{worst[1]} 次跳变）{extra}")
        if segs:
            lo, hi, rr = max(segs, key=lambda s: s[2])
            print(f"  → 最差角度段: θ[{lo:.1f},{hi:.1f}]°（{rr:.1f}mm）")
    else:
        print(f"  ✅ 合格（半径{r:.3f}m、相对残差{rel_resid*100:.2f}%、轴误差~{axis_err_deg:.3f}°），此扫可用")


if __name__ == "__main__":
    main()
