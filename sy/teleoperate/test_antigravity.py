"""Pinocchio 重力补偿台架测试，只读 leader 腰部 1、2，仅驱动右臂 11–17。

直接运行输出指定姿态的七个关节力矩。实机用 --live，base_link 的 +Y 竖直向下。右臂实测仅节点 12 的编码器方向与 URDF 相反。
启动时读取腰部和右臂实测姿态，测试期间腰部保持当前姿态。启动和退出时托住右臂。
"""

import argparse
from contextlib import ExitStack
from pathlib import Path
import time

import numpy as np
import pinocchio as pin


URDF = Path.home() / "workspace/gitprj/lerobot/sy/ms_rc_joint_limits/urdf/ms_rc.urdf"
RIGHT_NAMES = tuple(f"right_arm_joint_{i}" for i in range(1, 8))
MODEL_NAMES = tuple(f"rarm_j{i}" for i in range(7))
# 示教臂关节模组产品参数：关节输出端额定力矩，N·m，按 rarm_j0..6 排列。
RATED_NM = np.array([6.6, 6.6, 6.6, 6.6, 1.0, 1.0, 0.2])
PERIOD = 0.020


def indices(model, names):
    joints = []
    for name in names:
        if not model.existJointName(name):
            raise ValueError(f"URDF 缺少活动关节 {name}")
        joint = model.joints[model.getJointId(name)]
        if (joint.nq, joint.nv) != (1, 1):
            raise ValueError(f"{name} 应为单轴有限行程关节")
        joints.append(joint)
    return [j.idx_q for j in joints], [j.idx_v for j in joints]


def gravity_function(args):
    model = pin.buildModelFromUrdf(str(args.urdf))
    data = model.createData()
    model.gravity.linear = np.array(args.gravity, dtype=float)
    q = pin.neutral(model)
    torso, _ = indices(model, ("torso_j1", "torso_j2"))
    right_q, right_v = indices(model, MODEL_NAMES)

    def gravity(angles_deg, torso_deg):
        q[torso] = np.deg2rad(torso_deg)
        q[right_q] = np.deg2rad(angles_deg)
        if not np.isfinite(q[torso]).all():
            raise ValueError("腰部角度无效")
        if not np.isfinite(q[right_q]).all() or np.any(
            (q[right_q] < model.lowerPositionLimit[right_q] - 1e-8)
            | (q[right_q] > model.upperPositionLimit[right_q] + 1e-8)
        ):
            raise ValueError(f"姿态无效或超出 URDF 限位，右臂角度 {angles_deg}")
        torque = pin.computeGeneralizedGravity(model, data, q)[right_v]
        if not np.isfinite(torque).all():
            raise ValueError("模型返回非有限力矩")
        return torque

    return gravity


def read_torso_encoder_deg(device, node_ids):
    import ctypes as ct
    import eu_motor_py

    # EuMotorNode 构造时会写位置窗口。直接复用同一 CAN 设备上的只读 SDO。
    read = ct.CDLL(eu_motor_py.__file__).harmonic_readDirectory
    read.argtypes = [ct.c_uint8, ct.c_uint8, ct.c_uint16, ct.c_uint8,
                     ct.c_int, ct.c_void_p, ct.c_uint32]
    read.restype = ct.c_int
    def read_value(node, index, subindex, dtype, type_code):
        value = dtype()
        rc = read(device, node, index, subindex, type_code, ct.byref(value), 100)
        if rc:
            raise RuntimeError(f"腰部节点 {node} 读取 {index:#06x}/{subindex} 失败，SDK code {rc}")
        return value.value

    angles = []
    for node in node_ids:
        # 与 Eyou SDK 一致：旧模组直接给出每输出圈计数，新模组按编码器和速比换算。
        try:
            ppr = read_value(node, 0x6091, 2, ct.c_uint32, 0x07)
        except RuntimeError:
            ppr = 0
        if ppr <= 1:
            counts = read_value(node, 0x2025, 0, ct.c_uint32, 0x07)
            motor_rev = read_value(node, 0x26A2, 0, ct.c_uint16, 0x06)
            shaft_rev = read_value(node, 0x26A3, 0, ct.c_uint16, 0x06)
            if min(counts, motor_rev, shaft_rev) <= 0:
                raise ValueError(f"腰部节点 {node} 的编码器或减速比参数无效")
            ppr = counts * motor_rev / shaft_rev
        position = read_value(node, 0x6064, 0, ct.c_int32, 0x04)
        angles.append(position * 360.0 / ppr)
    return np.array(angles)


def run_hardware(args, gravity):
    import yaml
    from lerobot.motors.eyou.eyou_motor_hardware import EyouMotorHardware
    if __package__:
        from .zero_gravity import NAME_TO_JOINT
    else:
        from zero_gravity import NAME_TO_JOINT

    path = Path(__file__).with_name("trunk_config_supre_robot_joint.yaml")
    interfaces = yaml.safe_load(path.read_text())["hardware_interfaces"]
    (config,) = [entry["config"] for entry in interfaces if entry["type"] == "EyouMotorHardware"]
    by_name = {item["name"]: item for item in config["joints"]}
    torso_nodes = [by_name[name]["parameters"]["node_id"] for name in ("trunk_joint_1", "trunk_joint_2")]
    if torso_nodes != [1, 2]:
        raise ValueError(f"leader 腰部节点映射异常：{torso_nodes}")
    selected = [by_name[name] for name in RIGHT_NAMES]
    zero = []
    for node_id, item in enumerate(selected, 11):
        expected, ppr, raw_zero = NAME_TO_JOINT[item["name"]]
        if expected != node_id or item["parameters"]["node_id"] != node_id:
            raise ValueError(f"leader 右臂节点不匹配：{item}")
        zero.append(raw_zero * 360.0 / ppr)
        item["parameters"]["start_enabled"] = False

    hw = EyouMotorHardware()
    signs = np.array(args.signs)
    with ExitStack() as cleanup:
        if not hw.init(dict(config, joints=selected)):
            raise RuntimeError("右臂 CAN 初始化失败")
        # ExitStack 逆序执行；即使某节点清理失败，也继续处理其他节点。
        cleanup.callback(hw.can_manager_.stop_sync, config["can_device_index"])
        for motor in hw.motor_nodes_:
            cleanup.callback(motor.disable)
        encoder_deg = read_torso_encoder_deg(config["can_device_index"], torso_nodes)
        torso_deg = np.array(args.torso_signs) * (encoder_deg - args.torso_zero_deg)
        print("腰部初始实测姿态（URDF 角度，torso_j1/j2）", torso_deg.round(2), flush=True)
        if not hw.activate():
            raise RuntimeError("右臂反馈初始化失败")

        def read_angles():
            encoder = np.array([m.get_position() for m in hw.motor_nodes_])
            return signs * (encoder - zero) + args.offset_deg

        start_angles = read_angles()
        gravity(start_angles, torso_deg)
        print("右臂初始实测姿态（URDF 角度，j0..6）", start_angles.round(2), flush=True)
        for name, motor in zip(RIGHT_NAMES, hw.motor_nodes_):
            if not motor.configure_cst_mode(20, 0, False):
                raise RuntimeError(f"{name} 切换 CST 失败")
            cleanup.callback(motor.send_cst_target_torque, 0, 0, False)
            if motor.read_s8(0x6061, 0) != 10 or not (motor.read_u16(0x6041, 0) & 4):
                raise RuntimeError(f"{name} 未进入已使能的 CST 模式")

        start = time.monotonic()
        next_report = start
        while (now := time.monotonic()) - start < args.seconds:
            angles = read_angles()
            tau = gravity(angles, torso_deg)
            ramp = min(1.0, (now - start) / 0.5)
            raw = signs * tau * (1000.0 / RATED_NM) * ramp
            commands = np.rint(np.clip(raw, -args.limit, args.limit)).astype(int)
            for name, motor, command in zip(RIGHT_NAMES, hw.motor_nodes_, commands):
                if motor.send_cst_target_torque(int(command), 0, False) is False:
                    raise RuntimeError(f"{name} 力矩发送失败")
            if now >= next_report:
                print("模型 N·m", tau.round(3), "下发 ‰", commands, flush=True)
                next_report = now + 1
            time.sleep(max(0.0, PERIOD - (time.monotonic() - now)))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--urdf", type=Path, default=URDF)
    parser.add_argument("--live", action="store_true", help="连接 leader CAN，有力矩输出")
    parser.add_argument("--angles-deg", type=float, nargs=7, help="离线右臂 URDF 角度 j0..6")
    parser.add_argument("--torso-deg", type=float, nargs=2, help="离线腰部 URDF 角度，默认 0 0")
    parser.add_argument("--torso-signs", type=int, choices=[-1, 1], nargs=2, default=(1, 1),
                        help="腰部编码器到 URDF 的方向，节点 1、2")
    parser.add_argument("--torso-zero-deg", type=float, nargs=2, default=(0., 0.),
                        help="腰部处于 URDF 零位时的两个编码器角度")
    parser.add_argument("--gravity", type=float, nargs=3, default=(0.0, 9.81, 0.0), help="基座重力向量，默认 +Y 向下，m/s²")
    parser.add_argument("--signs", type=int, choices=[-1, 1], nargs=7,
                        default=(1, -1, 1, 1, 1, 1, 1),
                        help="编码器正向到 URDF 正向，按节点 11..17 排列，默认仅节点 12 反向")
    parser.add_argument("--offset-deg", type=float, nargs=7, default=[0.] * 7,
                        help="右臂自然下垂时的七个 URDF 角度，也是默认离线姿态")
    parser.add_argument("--seconds", type=float, default=5.0)
    parser.add_argument("--limit", type=int, default=100, help="每轴 CST 绝对上限，单位 ‰")
    args = parser.parse_args()
    if args.live and (args.angles_deg is not None or args.torso_deg is not None):
        parser.error("--live 从编码器读取角度，--angles-deg 和 --torso-deg 仅用于离线计算")
    if not np.isfinite(args.seconds) or args.seconds <= 0 or not 0 < args.limit <= 1000:
        parser.error("seconds 应为有限正数，limit 应在 1..1000 之间")
    if not np.isclose(np.linalg.norm(args.gravity), 9.81, atol=0.1):
        parser.error("--gravity 应为基座系中的地球重力加速度，模长约 9.81")
    gravity = gravity_function(args)
    if args.live:
        run_hardware(args, gravity)
    else:
        tau = gravity(args.angles_deg or args.offset_deg, args.torso_deg or (0., 0.))
        for name, value in zip(MODEL_NAMES, tau):
            print(f"{name}: {value:+.5f} N·m")


if __name__ == "__main__":
    main()
