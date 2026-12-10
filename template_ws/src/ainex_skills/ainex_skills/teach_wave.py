import os
import select
import sys

from ainex_motion.joint_commander import JointCommander
from ainex_motion.motion_player import MotionPlayer
from ainex_skills.wave_demo import LEFT_ARM, RIGHT_ARM, WAVES
from ament_index_python.packages import get_package_share_directory
import rclpy
from rclpy.node import Node
import yaml

NAMES = ['wave_left_up', 'wave_left_in', 'wave_left_out']


class TeachWave(Node):
    def __init__(self) -> None:
        super().__init__('teach_wave')
        self.yaml_path = os.path.realpath(os.path.join(
            get_package_share_directory('ainex_motion'), 'config', 'postures.yaml'
        ))
        with open(self.yaml_path, 'r') as f:
            self.postures = yaml.safe_load(f)

        self.commander = JointCommander(self)
        self.player = MotionPlayer(self.commander, self.postures)
        self.recorded: dict[str, dict[str, float]] = {}
        self.unlocked = False

        # 1. Stand up slowly
        self.get_logger().info('Standing up (2.5 s)...')
        self.player.play([('stand', 2.5)])
        self.create_timer(0.05, self.on_timer)

    def on_timer(self) -> None:
        now = self.get_clock().now().nanoseconds * 1e-9
        self.player.update(now)

        # Unlock left arm once stand is done
        if not self.unlocked and self.player.is_done():
            self.commander.unlock(LEFT_ARM)
            self.unlocked = True
            self.get_logger().info(f'Move arm to {NAMES[0]} (1/3) and press Enter...')
            return

        # 2. On Enter key press, read the left arm joints
        if self.unlocked and len(self.recorded) < 3:
            if select.select([sys.stdin], [], [], 0.0)[0]:
                sys.stdin.readline()
                fut = self.commander.read(LEFT_ARM)
                if fut is not None:
                    fut.add_done_callback(self.on_read)

    def on_read(self, future) -> None:
        values = future.result()
        if not values:
            return
        name = NAMES[len(self.recorded)]
        self.recorded[name] = {k: round(float(v), 3) for k, v in values.items()}
        self.get_logger().info(f'Recorded {name}: {self.recorded[name]}')

        if len(self.recorded) < 3:
            nxt = NAMES[len(self.recorded)]
            self.get_logger().info(
                f'Move arm to {nxt} ({len(self.recorded) + 1}/3) and press Enter...'
            )
            return

        # Save left, mirrored right (r = -l), and both to postures.yaml
        self.postures['wave_left_stand'] = {j: 0.0 for j in LEFT_ARM}
        self.postures['wave_right_stand'] = {j: 0.0 for j in RIGHT_ARM}
        self.postures['wave_both_stand'] = {
            **self.postures['wave_left_stand'],
            **self.postures['wave_right_stand'],
        }
        for sfx in ['up', 'in', 'out']:
            l_pose = self.recorded[f'wave_left_{sfx}']
            r_pose = {r: round(-l_pose[l], 3) for l, r in zip(LEFT_ARM, RIGHT_ARM)}
            self.postures[f'wave_left_{sfx}'] = l_pose
            self.postures[f'wave_right_{sfx}'] = r_pose
            self.postures[f'wave_both_{sfx}'] = {**l_pose, **r_pose}

        with open(self.yaml_path, 'w') as f:
            yaml.safe_dump(self.postures, f, sort_keys=False)
        self.get_logger().info(f'Saved wave postures to {self.yaml_path}')

        # 3. Lock the arm and play the recorded postures
        self.commander.lock(LEFT_ARM)
        w = WAVES['left']
        self.player.play(w['raise'] + w['cycle'] * 2 + w['lower'])


def main(args=None) -> None:
    rclpy.init(args=args)
    node = TeachWave()
    try:
        rclpy.spin(node)
    except KeyboardInterrupt:
        pass
    finally:
        node.destroy_node()
        if rclpy.ok():
            rclpy.shutdown()