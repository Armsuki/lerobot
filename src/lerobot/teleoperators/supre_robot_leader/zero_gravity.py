"""零重力漂浮（遥操作集成版）——DH 含耦合重力模型 + CST 后台补偿线程。

复用 fit_gravity_dh.py 的 DH 正向运动学 + 质量参数，封装成后台线程：持续读
整臂关节角 → 算 G(θ)（含末端耦合）→ 对目标关节下发 τ = G(θ) − kd·ω（重力
补偿 + 阻尼），钳位到 max_torque。目标关节 θ 钳在采样范围（robot2_trunk.yaml
限位）内，超出用边界值，防外推反向自转。

供 SupreRobotLeader（teleoperate）调用：connect() 后 start()，disconnect() 前
stop()。目标关节默认承重三关节 l1/l2/l4（左右臂共 6 个）。
"""

from __future__ import annotations

import json
import threading
import time

import numpy as np

# ── leader 关节名 -> (CAN node_id, pulses_per_rev, θ_zero raw) ──────────────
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
NAME_TO_JOINT = {name: (node_id, ppr, raw_zero) for name, node_id, ppr, raw_zero in JOINTS}

# ── DH 参数（每关节 α°, a_mm, d_mm, θ_zero°），关节序 joint_0(肩)~joint_6(腕) ──
DH = {
    "left": [
        (90, 0, 0, 1.42), (90, 0, 127, -1.45), (90, 0, 0, 5.91),
        (90, 0, 186, 7.72), (90, 0, 0, -1.66), (90, 94, 226, -2.85),
        (90, 0, 0, 4.31),
    ],
    "right": [
        (90, 0, 0, -0.5), (90, 0, 127, -1.62), (90, 0, 0, -3.65),
        (90, 0, -186, 1.64), (90, 0, 0, -1.43), (90, 94, -226, -5.24),
        (90, 0, 0, -3.52),
    ],
}
JOINT_NAMES = {
    "left": [f"left_arm_joint_{i}" for i in range(1, 8)],
    "right": [f"right_arm_joint_{i}" for i in range(1, 8)],
}
# 采样范围（robot2_trunk.yaml 限位），θ 钳位边界
SCAN_LIMITS = {
    "left_arm_joint_1": (-160, 160), "left_arm_joint_2": (-90, 20),
    "left_arm_joint_3": (-200, 200), "left_arm_joint_4": (-110, 110),
    "left_arm_joint_5": (-150, 150), "left_arm_joint_6": (-110, 110),
    "left_arm_joint_7": (-300, 300),
    "right_arm_joint_1": (-160, 160), "right_arm_joint_2": (-20, 90),
    "right_arm_joint_3": (-200, 200), "right_arm_joint_4": (-110, 110),
    "right_arm_joint_5": (-150, 150), "right_arm_joint_6": (-110, 110),
    "right_arm_joint_7": (-300, 300),
}
GRAVITY = np.array([0.0, 0.0, -9.81])


def base_rotation(side):
    z0 = np.array([-1.0, 0.0, 0.0]) if side == "left" else np.array([1.0, 0.0, 0.0])
    x0 = np.array([0.0, 0.0, 1.0])
    y0 = np.cross(z0, x0)
    return np.column_stack([x0, y0, z0])


def dh_transform(alpha_rad, a, d, theta):
    ca, sa = np.cos(alpha_rad), np.sin(alpha_rad)
    ct, st = np.cos(theta), np.sin(theta)
    return np.array([
        [ct, -st * ca, st * sa, a * ct],
        [st, ct * ca, -ct * sa, a * st],
        [0.0, sa, ca, d],
        [0.0, 0.0, 0.0, 1.0],
    ])


def forward_kinematics(dh, q, R0):
    T = np.eye(4)
    T[:3, :3] = R0
    origins = [np.zeros(3)]
    z_axes = [T[:3, 2].copy()]
    R_list = [T[:3, :3].copy()]
    for i, (alpha_deg, a_mm, d_mm, theta_zero_deg) in enumerate(dh):
        alpha = np.radians(alpha_deg)
        a = a_mm / 1000.0
        d = d_mm / 1000.0
        theta = np.radians(theta_zero_deg) + q[i]
        T = T @ dh_transform(alpha, a, d, theta)
        origins.append(T[:3, 3].copy())
        z_axes.append(T[:3, 2].copy())
        R_list.append(T[:3, :3].copy())
    return origins, z_axes, R_list


def gravity_regressor(dh, q, R0):
    origins, z_axes, R_list = forward_kinematics(dh, q, R0)
    n = len(dh)
    Phi = np.zeros((n, n * 4))
    for k in range(n):
        z = z_axes[k]
        o = origins[k]
        w = np.cross(z, GRAVITY)
        for j in range(k, n):
            o_next = origins[j + 1]
            c = float(np.dot(w, o_next - o))
            b = R_list[j + 1].T @ w
            Phi[k, j * 4 + 0] = c
            Phi[k, j * 4 + 1:j * 4 + 4] = b
    return Phi


def _clamp(x, lo, hi):
    return max(lo, min(hi, x))


class ZeroGravityFloat:
    """零重力漂浮后台线程：对目标关节下发 τ=G(θ)−kd·ω，其余关节不动。"""

    def __init__(self, hardware_manager, coefs_path, joints, kd=2.0,
                 max_torque=500.0, loop_ms=20, vel_alpha=0.3):
        self._hw = hardware_manager
        self._kd = kd
        self._max_torque = max_torque
        self._loop_ms = loop_ms
        self._vel_alpha = vel_alpha

        with open(coefs_path) as f:
            coefs = json.load(f)
        self._params = {
            "left": np.array(coefs["left"]["params"]),
            "right": np.array(coefs["right"]["params"]),
        }
        self._R0 = {"left": base_rotation("left"), "right": base_rotation("right")}

        # 目标关节：保存 motor、side、arm_idx、zero_deg、钳位边界、所属 Eyou 实例
        self._targets = []
        for name in joints:
            global_idx = hardware_manager.joint_order.index(name)
            mapping = hardware_manager._joint_map[global_idx]
            instance = mapping["instance"]
            hw_index = mapping["hw_index"]
            motor = instance.motor_nodes_[hw_index]
            _nid, ppr, raw_zero = NAME_TO_JOINT[name]
            side = "left" if name.startswith("left") else "right"
            arm_idx = JOINT_NAMES[side].index(name)
            lo, hi = SCAN_LIMITS[name]
            self._targets.append({
                "name": name, "side": side, "arm_idx": arm_idx,
                "motor": motor, "instance": instance,
                "zero_deg": raw_zero / ppr * 360.0,
                "clamp_lo": lo, "clamp_hi": hi,
            })

        # 整臂 14 关节的 motor + zero_deg（算 DH 的 G 需要整臂 θ）
        self._arm_motors = {}
        self._arm_zero_deg = {}
        for side in ("left", "right"):
            motors, zero_degs = [], []
            for n in JOINT_NAMES[side]:
                gi = hardware_manager.joint_order.index(n)
                m = hardware_manager._joint_map[gi]
                motor = m["instance"].motor_nodes_[m["hw_index"]]
                _nid, ppr, raw_zero = NAME_TO_JOINT[n]
                motors.append(motor)
                zero_degs.append(raw_zero / ppr * 360.0)
            self._arm_motors[side] = motors
            self._arm_zero_deg[side] = zero_degs

        self._stop_event = threading.Event()
        self._thread = None

    def _compute_G(self):
        """读整臂 θ（目标关节钳位），算左右臂 7 关节重力矩 G（‰）。返回 {side: ndarray[7]}。"""
        G = {}
        for side in ("left", "right"):
            thetas = [m.get_position() for m in self._arm_motors[side]]
            theta_rel = [thetas[i] - self._arm_zero_deg[side][i] for i in range(7)]
            # 钳位目标关节（防外推反向）
            for t in self._targets:
                if t["side"] == side:
                    idx = t["arm_idx"]
                    theta_rel[idx] = _clamp(theta_rel[idx], t["clamp_lo"], t["clamp_hi"])
            q = np.radians(theta_rel)
            G[side] = gravity_regressor(DH[side], q, self._R0[side]) @ self._params[side]
        return G

    def start(self):
        for t in self._targets:
            m = t["motor"]
            m.clear_fault()
            m.configure_cst_mode(20, 0, False)
        self._stop_event.clear()
        self._thread = threading.Thread(target=self._loop, daemon=True)
        self._thread.start()
        print(f"零重力漂浮已启动：{', '.join(t['name'] for t in self._targets)}")

    def _loop(self):
        dt = self._loop_ms / 1000.0
        theta_prev = {i: t["motor"].get_position() for i, t in enumerate(self._targets)}
        omega_f = {i: 0.0 for i in range(len(self._targets))}
        while not self._stop_event.is_set():
            G = self._compute_G()
            for i, t in enumerate(self._targets):
                m = t["motor"]
                theta = m.get_position()
                omega_raw = (theta - theta_prev[i]) / dt
                omega_f[i] = self._vel_alpha * omega_raw + (1 - self._vel_alpha) * omega_f[i]
                theta_prev[i] = theta
                g = float(G[t["side"]][t["arm_idx"]])
                tau = _clamp(g - self._kd * omega_f[i], -self._max_torque, self._max_torque)
                m.send_cst_target_torque(int(tau), 0, False)
            time.sleep(dt)

    def stop(self):
        self._stop_event.set()
        if self._thread is not None:
            self._thread.join(timeout=2.0)
        for t in self._targets:
            m = t["motor"]
            try:
                if not t["instance"]._relatch_csp(m):
                    print(f"[warn] {t['name']} 回锁 CSP 失败，已 disable 抱闸")
            except Exception:
                try:
                    m.disable()
                except Exception:
                    pass
        print("零重力漂浮已停止。")
