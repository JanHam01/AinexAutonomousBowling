"""Joint motion library: open-loop commanding of the AiNex joints."""

import os

from ament_index_python.packages import get_package_share_directory
from rclpy.node import Node
from rclpy.task import Future
from servo_interfaces.msg import SetJointLock, SetServoPositions
from servo_interfaces.srv import GetJointPosition
import yaml


class JointCommander:
    """Commands the AiNex joints by URDF joint name."""

    # status values of SetJointLock
    LOCKED = 1
    UNLOCKED = 0

    def __init__(self, node: Node) -> None:
        """Load the joint name -> servo ID mapping of ainex_description."""
        self._node: Node = node

        path = os.path.join(get_package_share_directory('ainex_description'),
                            'config', 'joint_ids.yaml')
        with open(path, 'r') as f:
            self._ids: dict[str, int] = yaml.safe_load(f)  # {'head_pan': 23}

        self._pos_pub = node.create_publisher(
            SetServoPositions, '/set_joint_positions', 10)
        self._lock_pub = node.create_publisher(SetJointLock, '/lock_joint', 10)
        self._read_cli = node.create_client(GetJointPosition, '/get_joint_positions')

        # Open loop: last commanded position per joint, None if unknown.
        self._commanded: dict[str, float | None] = {}

    def _to_ids(self, names: list[str]) -> list[int] | None:
        """Map joint names to servo IDs, None if any name is unknown."""
        unknown = [n for n in names if n not in self._ids]
        if unknown:
            self._node.get_logger().error(f'Unknown joint names: {unknown}')
            return None
        return [self._ids[n] for n in names]

    def set_positions(self, targets: dict[str, float], duration: float) -> None:
        """Send joint targets {name: rad} to reach within duration seconds."""
        if not targets:
            return
        ids = self._to_ids(list(targets))
        if ids is None:
            return

        msg = SetServoPositions()
        msg.ids = ids
        msg.positions = [float(v) for v in targets.values()]
        msg.duration = float(duration)
        self._pos_pub.publish(msg)

        for name, value in targets.items():
            self._commanded[name] = float(value)

    def lock(self, names: list[str]) -> None:
        """Lock the given joints."""
        self._publish_lock(names, self.LOCKED)

    def unlock(self, names: list[str]) -> None:
        """Unlock the given joints, their positions become unknown."""
        if not self._publish_lock(names, self.UNLOCKED):
            return
        for name in names:
            self._commanded[name] = None

    def read(self, names: list[str]) -> Future | None:
        """
        Read the given joints asynchronously, only when nothing streams.

        The measured positions become the commanded positions once the
        response arrives. Returns a future that completes after they are
        stored, with {name: rad} as result (None if the read failed), or None
        if no request was sent.
        """
        if not names:
            return None
        ids = self._to_ids(names)
        if ids is None:
            return None
        if not self._read_cli.service_is_ready():
            self._node.get_logger().warn(
                'Service /get_joint_positions is not available')
            return None

        request = GetJointPosition.Request()
        request.ids = ids
        done = Future()
        call = self._read_cli.call_async(request)
        call.add_done_callback(
            lambda f, names=list(names): self._on_read(names, f, done))
        return done

    def servo_ids(self, names: list[str]) -> list[int] | None:
        """Return the servo IDs of names, None if any name is unknown."""
        return self._to_ids(names)

    def commanded(self, name: str) -> float | None:
        """Return the last commanded position of name, None if unknown."""
        return self._commanded.get(name)

    def _on_read(self, names: list[str], call: Future, done: Future) -> None:
        """Store the measured positions of a finished read, then complete done."""
        try:
            response = call.result()
        except Exception as e:
            self._node.get_logger().error(f'Reading {names} failed: {e}')
            done.set_result(None)
            return
        if response is None or len(response.position) != len(names):
            self._node.get_logger().error(f'Invalid response when reading {names}')
            done.set_result(None)
            return

        values = {name: float(v) for name, v in zip(names, response.position)}
        self._commanded.update(values)
        done.set_result(values)

    def _publish_lock(self, names: list[str], status: int) -> bool:
        """Publish one SetJointLock message, False if nothing was sent."""
        if not names:
            return False
        ids = self._to_ids(names)
        if ids is None:
            return False

        msg = SetJointLock()
        msg.ids = ids
        msg.status = [status] * len(ids)
        self._lock_pub.publish(msg)
        return True
