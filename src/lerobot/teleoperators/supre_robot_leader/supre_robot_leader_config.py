from dataclasses import dataclass, field
from pathlib import Path
from lerobot.cameras import CameraConfig

from lerobot.teleoperators.config import TeleoperatorConfig

_DEFAULT_JOINT_CONFIG_PATH = "config_supre_robot_joint.yaml"
    
@TeleoperatorConfig.register_subclass("supre_robot_leader")
@dataclass
class SupreRobotLeaderConfig(TeleoperatorConfig):
    """Configuration for the SupreRobot."""
    joint_config_file: str = _DEFAULT_JOINT_CONFIG_PATH
    joint_direction: list= field(default_factory=lambda: [1, 1, 1, -1, 1, -1,1, 1, -1, 1, 1, 1, -1,1])
    # 零重力漂浮（遥操作时对承重关节做重力补偿）
    zero_gravity: bool = False
    zero_gravity_joints: list = field(default_factory=lambda: [
        "left_arm_joint_1", "left_arm_joint_2", "left_arm_joint_4",
        "right_arm_joint_1", "right_arm_joint_2", "right_arm_joint_4",
    ])
    zero_gravity_coefs_path: str = "gravity_dh_coefs.json"
    zero_gravity_kd: float = 2.0
    zero_gravity_max_torque: float = 500.0