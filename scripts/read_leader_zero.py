#!/usr/bin/env python3
"""读 leader（试教臂）各关节编码器原始读数，用于定 θ_zero。

用法：把试教臂「自然下垂」放稳，运行本脚本，输出各关节 0x6064 的
原始 pulse + 按各关节减速比换算的角度（度）。把自然下垂姿态下的读数
记下来，就是各关节的 θ_zero。

必须在机器人机上运行（依赖 eu_motor_py / CAN）。**先给试教臂上电。**

只 init() 不 activate()：不使能电机、不改变任何机械状态，纯只读 0x6064，
所以读的时候电机保持当前姿态不动，测得的才是真实零点。

pulses-per-rev（0x6064 输出轴一圈脉冲数，实测 0420_1.log）：
  joint_1~6（PP 行星 36:1） → 2359296
  joint_7  （PP05-6 夹爪 6:1） →  393216

稳定性验证：断电重启后再跑一次，对比两次 raw。完全一致 = 绝对编码器，
θ_zero 可长期复用；每次上电都变 = 增量编码器，需每次上电重标定。
"""

from __future__ import annotations

import argparse
import sys

try:
    import eu_motor_py  # noqa: F401
except ImportError:
    sys.exit("eu_motor_py 不可用，本脚本必须在机器人机上运行。")

from lerobot.motors.eyou.eyou_motor_hardware import EyouMotorHardware

# leader 关节名 -> (CAN node_id, 输出轴一圈脉冲数)
# 顺序与 config_supre_robot_joint.yaml 的 joint_order 一致：left 21~27 在前。
JOINTS = [
    ("left_arm_joint_1", 21, 2359296),
    ("left_arm_joint_2", 22, 2359296),
    ("left_arm_joint_3", 23, 2359296),
    ("left_arm_joint_4", 24, 2359296),
    ("left_arm_joint_5", 25, 2359296),
    ("left_arm_joint_6", 26, 2359296),
    ("left_arm_joint_7", 27, 393216),   # PP05-6 夹爪 6:1
    ("right_arm_joint_1", 11, 2359296),
    ("right_arm_joint_2", 12, 2359296),
    ("right_arm_joint_3", 13, 2359296),
    ("right_arm_joint_4", 14, 2359296),
    ("right_arm_joint_5", 15, 2359296),
    ("right_arm_joint_6", 16, 2359296),
    ("right_arm_joint_7", 17, 393216),  # PP05-6 夹爪 6:1
]

CAN_DEVICE_INDEX = 0  # leader 用 CAN0（config_supre_robot_joint.yaml 里 can_device_index: 0）


def _read_safe(fn, *args):
    try:
        return fn(*args)
    except Exception:
        return None


def main(argv=None) -> None:
    p = argparse.ArgumentParser(description=__doc__,
                                formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--device", type=int, default=CAN_DEVICE_INDEX,
                   help="CAN device index（leader 默认 0）")
    p.add_argument("--can-baud-rate", default="1M", choices=["1M", "500K", "250K"],
                   help="CAN 波特率（默认 1M）")
    args = p.parse_args(argv)

    hw = EyouMotorHardware()
    config = {
        "can_device_index": args.device,
        "can_baud_rate": args.can_baud_rate,
        "joints": [
            {"name": name, "parameters": {"node_id": node_id}}
            for name, node_id, _ppr in JOINTS
        ],
    }
    if not hw.init(config):
        sys.exit("[error] EyouMotorHardware.init 失败")

    print(f"\n{'joint':<20} {'0x6064 raw':>12} {'deg':>10}")
    print("-" * 46)
    for i, (name, _node_id, ppr) in enumerate(JOINTS):
        motor = hw.motor_nodes_[i]
        raw = _read_safe(motor.read_s32, 0x6064, 0)  # 原始 pulse（θ_zero 核心值）
        if raw is None:
            print(f"{name:<20} {'UNREADABLE':>12}")
            continue
        deg = raw / ppr * 360.0
        print(f"{name:<20} {raw:>12} {deg:>10.2f}")

    print("\n→ 自然下垂姿态下，上表各关节的「0x6064 raw」列就是该关节的 θ_zero。")
    print("  断电重启后重跑一次，两次 raw 完全一致 → 绝对编码器，可长期复用。")


if __name__ == "__main__":
    main()
