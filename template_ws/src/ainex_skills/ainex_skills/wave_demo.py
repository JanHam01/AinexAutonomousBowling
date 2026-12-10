import os

from ainex_motion.joint_commander import JointCommander
from ainex_motion.motion_player import MotionPlayer
from ament_index_python.packages import get_package_share_directory
import rclpy
from rclpy.node import Node
from std_msgs.msg import String
import yaml

LEFT_ARM = ['l_sho_pitch', 'l_sho_roll', 'l_el_pitch', 'l_el_yaw']
RIGHT_ARM = ['r_sho_pitch', 'r_sho_roll', 'r_el_pitch', 'r_el_yaw']

# Three separate motions per side: raise, one wave cycle, and lower
WAVES = {
    'left': {
        'raise': [('wave_left_up', 1.0)],
        'cycle': [('wave_left_in', 0.45), ('wave_left_out', 0.45)],
        'lower': [('wave_left_up', 0.4), ('wave_left_stand', 1.0)],
    },
    'right': {
        'raise': [('wave_right_up', 1.0)],
        'cycle': [('wave_right_in', 0.45), ('wave_right_out', 0.45)],
        'lower': [('wave_right_up', 0.4), ('wave_right_stand', 1.0)],
    },
    'both': {
        'raise': [('wave_both_up', 1.0)],
        'cycle': [('wave_both_in', 0.45), ('wave_both_out', 0.45)],
        'lower': [('wave_both_up', 0.4), ('wave_both_stand', 1.0)],
    },
}


class WaveDemo(Node):
    def __init__(self) -> None:
        super().__init__('wave_demo')
        path = os.path.join(
            get_package_share_directory('ainex_motion'), 'config', 'postures.yaml'
        )
        with open(path, 'r') as f:
            postures = yaml.safe_load(f)

        self.commander = JointCommander(self)
        self.player = MotionPlayer(self.commander, postures)
        self.queue: list[tuple[list, int]] = []

        # Stand up slowly at startup
        self.player.play([('stand', 2.5)])

        self.create_subscription(String, '/wave_demo/command', self.on_command, 10)
        self.create_timer(0.02, self.on_timer)

    def on_command(self, msg: String) -> None:
        cmd = msg.data.strip().lower()
        # Reject unknown commands
        if cmd not in WAVES:
            self.get_logger().error(
                f"Unknown command '{msg.data}', expected one of: {', '.join(WAVES)}")
            return
        # Ignore commands while a motion (stand-up or wave) is still running
        if not self.player.is_done() or self.queue:
            self.get_logger().warn(
                f"Ignoring '{cmd}': a motion is still running")
            return

        self.get_logger().info(f"Starting wave '{cmd}'")
        w = WAVES[cmd]
        self.queue = [(w['cycle'], 2), (w['lower'], 0)]
        self.player.play(w['raise'], repeat=0)

    def on_timer(self) -> None:
        now = self.get_clock().now().nanoseconds * 1e-9
        self.player.update(now)
        if self.player.is_done() and self.queue:
            steps, repeat = self.queue.pop(0)
            self.player.play(steps, repeat=repeat)
            self.player.update(now)


def main(args=None) -> None:
    rclpy.init(args=args)
    node = WaveDemo()
    try:
        rclpy.spin(node)
    except KeyboardInterrupt:
        pass
    finally:
        node.destroy_node()
        if rclpy.ok():
            rclpy.shutdown()