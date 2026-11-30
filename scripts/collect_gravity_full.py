#!/usr/bin/env python3
"""完整重力辨识采样（按关节限位 + 承重关节耦合，精度优先）。

按 robot2_trunk.yaml 的关节限位采样，覆盖真实工作范围，一次采到位。
目标关节 = 承重关节 l1/l2/l4（肩1/肩2/肘2），但为了 DH 模型耦合项，所有
7 关节都采（末端 l3/l5/l6/l7 姿态影响 l1/l2/l4 的重力矩）。

两类采样：
  1) 单关节扫描：每关节扫到限位（承重关节步长小，垂直/轻载关节步长大）
  2) 承重关节两两组合：l1×l2、l1×l4、l2×l4 各 3×3=9 点（耦合关键）

机制：disable → 手动摆到目标 → 回车（enable 自锁）→ 松手 → 读扭矩记录。

必须在机器人机上运行。**先上电。**

用法：
    python scripts/collect_gravity_full.py --side left --out gravity_full_left.jsonl
    python scripts/collect_gravity_full.py --side right --out gravity_full_right.jsonl
"""

from __future__ import annotations

import argparse
import datetime
import json
import sys
import time

try:
    import eu_motor_py  # noqa: F401
except ImportError:
    sys.exit("eu_motor_py 不可用，本脚本必须在机器人机上运行。")

from lerobot.motors.eyou.eyou_motor_hardware import EyouMotorHardware

JOINTS = [
    ("left_arm_joint_1", 21, 2359296, -4743),
    ("left_arm_joint_2", 22, 2359296, -10305),
    ("left_arm_joint_3", 23, 2359296, 56978),
    ("left_arm_joint_4", 24, 2359296, 10019),
    ("left_arm_joint_5", 25, 2359296, -51548),
    ("left_arm_joint_6", 26, 2359296, -13397),
    ("left_arm_joint_7", 27, 393216, -2464),
    ("right_arm_joint_1", 11, 2359296, 10766),
    ("right_arm_joint_2", 12, 2359296, -9175),
    ("right_arm_joint_3", 13, 2359296, -60817),
    ("right_arm_joint_4", 14, 2359296, 1361),
    ("right_arm_joint_5", 15, 2359296, 6894),
    ("right_arm_joint_6", 16, 2359296, -7021),
    ("right_arm_joint_7", 17, 393216, -1369),
]

# 每关节扫描范围（相对自然下垂，度）+ 步长（robot2_trunk.yaml 限位）
SCAN = {
    "left_arm_joint_1": (-160, 160, 20),
    "left_arm_joint_2": (-90, 20, 15),
    "left_arm_joint_3": (-200, 200, 50),
    "left_arm_joint_4": (-110, 110, 20),
    "left_arm_joint_5": (-150, 150, 50),
    "left_arm_joint_6": (-110, 110, 55),
    "left_arm_joint_7": (-300, 300, 100),
    "right_arm_joint_1": (-160, 160, 20),
    "right_arm_joint_2": (-20, 90, 15),
    "right_arm_joint_3": (-200, 200, 50),
    "right_arm_joint_4": (-110, 110, 20),
    "right_arm_joint_5": (-150, 150, 50),
    "right_arm_joint_6": (-110, 110, 55),
    "right_arm_joint_7": (-300, 300, 100),
}

# 承重关节（零重力目标）：肩1/肩2/肘2
BEARING = {
    "left": ["left_arm_joint_1", "left_arm_joint_2", "left_arm_joint_4"],
    "right": ["right_arm_joint_1", "right_arm_joint_2", "right_arm_joint_4"],
}

CAN_DEVICE_INDEX = 0


def _angles(min_deg, max_deg, step):
    """生成 min..max 的角度序列（含 0，round 到 1 位）。"""
    out = []
    v = min_deg
    while v <= max_deg + 1e-9:
        out.append(round(v, 1))
        v += step
    return out


def _combo_angles(joint_name):
    """承重关节组合用的 3 档：负半 / 0 / 正半。"""
    mn, mx, _ = SCAN[joint_name]
    return [round(mn / 2, 1), 0.0, round(mx / 2, 1)]


def _read_safe(fn, *args):
    try:
        return fn(*args)
    except Exception:
        return None


def _read_torque(motor):
    fb = _read_safe(motor.get_latest_feedback)
    if fb is not None and fb.last_update_time > datetime.timedelta(0):
        return float(fb.torque_milli)
    return float(motor.get_torque())


def _read_pose(motors):
    pose = {}
    for i, (name, _nid, ppr, raw_zero) in enumerate(JOINTS):
        motor = motors[i]
        theta_deg = motor.get_position()
        zero_deg = raw_zero / ppr * 360.0
        theta_rel = theta_deg - zero_deg
        taus = [_read_torque(motor) for _ in range(3)]
        pose[name] = {
            "theta_deg": round(theta_rel, 4),
            "tau": round(sum(taus) / len(taus), 3),
        }
    return pose


def _disable_all(motors):
    for m in motors:
        try:
            m.disable()
        except Exception:
            pass


def _enable_hold(hw, motors):
    for i, (name, _nid, _ppr, _z) in enumerate(JOINTS):
        motor = motors[i]
        if not motor.clear_fault():
            raise RuntimeError(f"clear_fault 失败: {name}")
        motor.configure_csp_mode(0, False)
        mode_ok = False
        for _ in range(10):
            time.sleep(0.05)
            if _read_safe(motor.read_u8, 0x6061, 0) == 8:
                mode_ok = True
                break
        if not mode_ok:
            raise RuntimeError(f"切 CSP 失败: {name}")
        settled = motor.get_position()
        motor.send_csp_target_position(settled, 0, False)
        hw._enable_operation(motor)
        latched = False
        for _ in range(10):
            time.sleep(0.05)
            sw = _read_safe(motor.read_u16, 0x6041, 0)
            if sw is not None and sw & 0x04:
                latched = True
                break
        if not latched:
            raise RuntimeError(f"使能失败: {name}")


def _wait_stable(motors, threshold_deg=0.05, settle_s=1.5, poll_s=0.2):
    time.sleep(settle_s)
    prev = [m.get_position() for m in motors]
    streak = 0
    for _ in range(5):
        time.sleep(poll_s)
        cur = [m.get_position() for m in motors]
        max_delta = max(abs(c - p) for c, p in zip(cur, prev))
        prev = cur
        if max_delta < threshold_deg:
            streak += 1
            if streak >= 2:
                return True
        else:
            streak = 0
    return False


def main(argv=None) -> None:
    p = argparse.ArgumentParser(description=__doc__,
                                formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--side", choices=["left", "right"], required=True,
                   help="采哪一臂")
    p.add_argument("--device", type=int, default=CAN_DEVICE_INDEX)
    p.add_argument("--can-baud-rate", default="1M", choices=["1M", "500K", "250K"])
    p.add_argument("--out", default="gravity_full.jsonl")
    args = p.parse_args(argv)

    hw = EyouMotorHardware()
    config = {
        "can_device_index": args.device,
        "can_baud_rate": args.can_baud_rate,
        "joints": [
            {"name": name, "parameters": {"node_id": node_id}}
            for name, node_id, _ppr, _z in JOINTS
        ],
    }
    if not hw.init(config):
        sys.exit("[error] EyouMotorHardware.init 失败")
    motors = hw.motor_nodes_

    side_joints = [j for j in JOINTS if j[0].startswith(args.side)]
    bearing = BEARING[args.side]

    # 构建采样任务列表：(描述, combo dict)
    tasks = []
    # 1) 单关节扫描
    for name, _, _, _ in side_joints:
        mn, mx, step = SCAN[name]
        for a in _angles(mn, mx, step):
            tasks.append((f"{name} = {a:+.0f}°", {name: a}))
    # 2) 承重关节两两组合
    for ja, jb in [(bearing[0], bearing[1]), (bearing[0], bearing[2]), (bearing[1], bearing[2])]:
        for a in _combo_angles(ja):
            for b in _combo_angles(jb):
                tasks.append((f"{ja}={a:+.0f}° {jb}={b:+.0f}°", {ja: a, jb: b}))

    print(f"\n{args.side} 臂，共 {len(tasks)} 个采样点。")

    samples = []
    _disable_all(motors)
    print("已 disable 全部关节，臂自由。")

    try:
        for idx, (desc, combo) in enumerate(tasks, 1):
            _disable_all(motors)
            print(f"\n[{idx}/{len(tasks)}] 请摆：{desc}（其余关节自然下垂）")
            input("    摆好后按回车（电机自锁，随后请松手）...")

            try:
                _enable_hold(hw, motors)
            except RuntimeError as e:
                print(f"[error] enable 失败: {e}，跳过")
                _disable_all(motors)
                continue

            print("    已自锁，请松手 ...")
            if not _wait_stable(motors):
                print("[warn] 未稳定，作废该点")
                _disable_all(motors)
                continue

            pose = _read_pose(motors)
            samples.append({"index": len(samples), "combo": combo, "pose": pose})
            print(f"[记录 {len(samples)}] 完成")
            _disable_all(motors)
    except (KeyboardInterrupt, EOFError):
        print("\n[中断] 保存已采集样本。")
    finally:
        _disable_all(motors)
        print("\n已 disable 所有关节。")

    if samples:
        with open(args.out, "w") as f:
            for s in samples:
                f.write(json.dumps(s, ensure_ascii=False) + "\n")
        print(f"已保存 {len(samples)} 个样本到 {args.out}")
    else:
        print("未采集到样本。")


if __name__ == "__main__":
    main()
