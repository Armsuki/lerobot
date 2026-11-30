#!/usr/bin/env python3
"""重力模型版零重力漂浮（leader 试教臂）。

用辨识出的重力模型 τ=G(θ) 实时做前馈补偿，替代"扭矩记忆"（rubber-band 拉回）。

控制律（20ms 循环，逐关节）：

    τ = G(θ_rel) + kp·(θ0−θ) − kd·ω

    θ_rel = θ − θ_zero          （相对自然下垂，度，转弧度算 G）
    θ0    = 低通跟随 θ          （静止时弹簧≈0，无 rubber-band）
    kp 只是小兜底弹簧，kd 阻尼。

两种模型（--model）：
    single : τ = A·sinθ + B·cosθ + C（单关节，无耦合）
    dh     : DH 结构含耦合模型（fit_gravity_dh.py 拟合的质量参数）

必须在机器人机上运行（依赖 eu_motor_py / CAN）。**先上电。**

用法：
    # 单关节模型
    python scripts/zero_g_float_model.py --coefs gravity_coefs.json \
        --joints left_arm_joint_1,left_arm_joint_2 --backup-kp 0 --kd 2

    # DH 含耦合模型（肩部受末端姿态影响小）
    python scripts/zero_g_float_model.py --coefs gravity_dh_coefs.json --model dh \
        --joints left_arm_joint_1,left_arm_joint_2 --backup-kp 0 --kd 2
"""

from __future__ import annotations

import argparse
import json
import math
import sys
import time

try:
    import eu_motor_py  # noqa: F401
except ImportError:
    sys.exit("eu_motor_py 不可用，本脚本必须在机器人机上运行。")

import numpy as np

from lerobot.motors.eyou.eyou_motor_hardware import EyouMotorHardware
from lerobot.motors.eyou.cst_soft_spring import CompliantDriftTrip, CstSoftSpringController

# leader 关节名 -> (CAN node_id, 输出轴一圈脉冲数, θ_zero 的 0x6064 raw)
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

CAN_DEVICE_INDEX = 0
NAME_TO_IDX = {name: i for i, (name, *_r) in enumerate(JOINTS)}


def main(argv=None) -> None:
    p = argparse.ArgumentParser(description=__doc__,
                                formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--coefs", default="gravity_coefs.json",
                   help="系数文件（single: fit_gravity.py 输出；dh: fit_gravity_dh.py 输出）")
    p.add_argument("--model", choices=["single", "dh"], default="single",
                   help="重力模型：single=单关节 sin/cos；dh=DH 结构含耦合")
    p.add_argument("--joints", default=None,
                   help="逗号分隔的漂浮关节名（默认全部 14 个）")
    p.add_argument("--device", type=int, default=CAN_DEVICE_INDEX)
    p.add_argument("--can-baud-rate", default="1M", choices=["1M", "500K", "250K"])
    p.add_argument("--backup-kp", type=float, default=3.0,
                   help="兜底弹簧增益（‰/度），默认 3，小值")
    p.add_argument("--kd", type=float, default=5.0, help="阻尼增益（‰/(度/s)）")
    p.add_argument("--max-torque", type=float, default=500.0,
                   help="扭矩钳位（‰），默认 500")
    p.add_argument("--max-omega", type=float, default=60.0,
                   help="失控速度阈值（°/s），连续超限自动停（默认 60）")
    p.add_argument("--seconds", type=float, default=60.0, help="最长漂浮时长")
    p.add_argument("--loop-ms", type=int, default=20, help="循环周期 ms")
    args = p.parse_args(argv)

    with open(args.coefs) as fh:
        coefs = json.load(fh)

    if args.joints:
        sel = [s.strip() for s in args.joints.split(",")]
    else:
        sel = [name for name, *_r in JOINTS]

    for name in sel:
        if name not in NAME_TO_IDX:
            sys.exit(f"[error] 未知关节 {name}")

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

    node_indices = [NAME_TO_IDX[name] for name in sel]
    motors = [hw.motor_nodes_[i] for i in node_indices]
    names = [hw.joint_names_[i] for i in node_indices]
    sel_global_idx = [NAME_TO_IDX[name] for name in sel]

    # ---- 准备重力模型 ----
    zero_deg = [raw_zero / ppr * 360.0 for _, _, ppr, raw_zero in JOINTS]

    if args.model == "dh":
        import fit_gravity_dh  # 同目录（DH 参数 + 正向运动学）
        dh_params = {
            "left": np.array(coefs["left"]["params"]),
            "right": np.array(coefs["right"]["params"]),
        }
        dh_R0 = {
            "left": fit_gravity_dh.base_rotation("left"),
            "right": fit_gravity_dh.base_rotation("right"),
        }
        A = B = C = None
    else:
        # single：校验每个选中关节有 A/B/C
        A, B, C = [], [], []
        for name in sel:
            if name not in coefs:
                sys.exit(f"[error] {args.coefs} 里没有 {name} 的系数")
            A.append(coefs[name]["A"])
            B.append(coefs[name]["B"])
            C.append(coefs[name]["C"])

    print(f"\n漂浮关节：{', '.join(names)}  （模型: {args.model}）")

    # ---- 切 CST ----
    print("\n切 CST ...")
    for j, m in enumerate(motors):
        if not m.clear_fault():
            sys.exit(f"[error] clear_fault 失败: {names[j]}")
        if not m.configure_cst_mode(20, 0, False):
            sys.exit(f"[error] configure_cst_mode 失败: {names[j]}")

    dt = args.loop_ms / 1000.0
    theta0 = [m.get_position() for m in motors]
    controllers = [
        CstSoftSpringController(
            kp=args.backup_kp, kd=args.kd, theta0=theta0[j], dt=dt,
            vel_alpha=0.3, tau_ff=0.0,
            spring_limit=args.max_torque, damp_limit=args.max_torque,
            total_limit=args.max_torque,
        )
        for j in range(len(motors))
    ]

    print(f"已进入零重力漂浮，拖到哪停哪。Ctrl-C 结束并回锁 CSP。")
    t_end = time.perf_counter() + args.seconds
    overspeed = [0] * len(motors)
    try:
        while time.perf_counter() < t_end:
            # 计算选中关节的重力前馈 G（一次算完，避免重复读）
            if args.model == "dh":
                thetas = [hw.motor_nodes_[i].get_position() for i in range(14)]
                theta_rel = [thetas[i] - zero_deg[i] for i in range(14)]
                q_left = np.radians(theta_rel[0:7])
                G_left = fit_gravity_dh.gravity_regressor(
                    fit_gravity_dh.DH["left"], q_left, dh_R0["left"]) @ dh_params["left"]
                q_right = np.radians(theta_rel[7:14])
                G_right = fit_gravity_dh.gravity_regressor(
                    fit_gravity_dh.DH["right"], q_right, dh_R0["right"]) @ dh_params["right"]
                G_sel = []
                for idx in sel_global_idx:
                    G_sel.append(float(G_left[idx]) if idx < 7 else float(G_right[idx - 7]))
            else:
                G_sel = []
                for j, name in enumerate(names):
                    theta = motors[j].get_position()
                    theta_rel = theta - zero_deg[NAME_TO_IDX[name]]
                    G_sel.append(A[j] * math.sin(math.radians(theta_rel))
                                 + B[j] * math.cos(math.radians(theta_rel)) + C[j])

            for j, m in enumerate(motors):
                theta = m.get_position()
                controllers[j].theta0 = 0.02 * theta + 0.98 * controllers[j].theta0
                controllers[j].tau_ff = G_sel[j]
                step = controllers[j].step(theta)
                m.send_cst_target_torque(step.tau, 0, False)
                # 失控检测：速度持续超限 → 自动停机，防 G(θ) 异常时自己转
                if abs(step.omega_f) > args.max_omega:
                    overspeed[j] += 1
                    if overspeed[j] >= 10:
                        raise CompliantDriftTrip(
                            f"{names[j]} 速度 {step.omega_f:+.1f}°/s 持续超限 "
                            f"(阈值 {args.max_omega}°/s)")
                else:
                    overspeed[j] = 0
            time.sleep(dt)
    except (KeyboardInterrupt, CompliantDriftTrip) as e:
        if isinstance(e, CompliantDriftTrip):
            print(f"\n[安全停机] {e}")
        else:
            print("\n[结束] 回锁 CSP ...")
    finally:
        for j, m in enumerate(motors):
            if not hw._relatch_csp(m):
                print(f"[warn] {names[j]} 回锁 CSP 失败，已 disable 掉电抱闸")
        print("完成。")


if __name__ == "__main__":
    main()
