# Copyright 2017 ROBOTIS CO., LTD. (original C++ op3_walking_module.cpp, author: Kayman)
# Copyright 2026 TUM (Python port for AiNex)
#
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#
#     http://www.apache.org/licenses/LICENSE-2.0
#
# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions and
# limitations under the License.
"""
Port of the ROBOTIS OP3 walking module (op3_walking_module/src/op3_walking_module.cpp)
for AiNex. No ROS dependency.

Ported from the version before commit c8780c7 (2024-10-30, "add joint pit gain set
for each phase"). That commit snaps the gait time to the foot apex in processPhase
(skipping up to half a control cycle twice per period), prints the foot targets
every cycle and adds empty gain-scheduling stubs; none of it is used here.

Function names follow the C++ source (update_time_param = updateTimeParam, ...),
so the two can be read side by side. Interface:

    engine = WalkingEngine(params)          # dict in walking_param.yaml units
    engine.set_walking_param(params)        # takes effect at the next phase boundary, as in OP3
    engine.start(); engine.stop()
    max_move_deg, t, goals = engine.run(present)   # one control cycle (trajectory_step_s)
    engine.walk_finish()

Parameter units (walking_param.yaml): lengths in m, period_time in ms,
hip_pitch_offset / pelvis_offset / angle_move_amplitude / init_*_offset angles
in degrees.

Differences to op3_walking_module.cpp:
- IK: exact closed-form IK of the AiNex URDF leg (leg_ik.py) instead of the
  idealised OP3 leg.
- Trunk lean: hip_pitch_offset is applied as a rotation of the foot targets
  about the hip axis, so the soles stay parallel to the ground while the hips
  roll and yaw. OP3 adds it to the hip pitch joints, which turns the feet as
  soon as the hip roll/yaw joints tilt the hip pitch axis (body sway,
  sideways steps, turning).
- When walking ends in the middle of a double support phase, the gait time is
  reset to 0, so every start begins with the left foot.
- Gyro feedback (sensoryFeedback) takes the gyro as an argument of run().
- No move_aim_on: it only reversed the turn direction (same as negating
  angle_move_amplitude).
"""

import math

from .leg_ik import LEG_JOINTS, LegIK, rot_y, rpy_to_matrix

# Joint order of the OP3 module (joint_table_)
JOINT_NAMES = ('r_hip_yaw', 'r_hip_roll', 'r_hip_pitch', 'r_knee', 'r_ank_pitch', 'r_ank_roll',
               'l_hip_yaw', 'l_hip_roll', 'l_hip_pitch', 'l_knee', 'l_ank_pitch', 'l_ank_roll',
               'r_sho_pitch', 'l_sho_pitch')
JOINT_INDEX = {name: i for i, name in enumerate(JOINT_NAMES)}

# OP3 joint_axis_direction for AiNex: maps OP3's internal angles to the
# URDF/servo convention. Only used for what OP3 adds on joint level (pelvis offset,
# gyro feedback, arm swing). Shoulders (1, -1) as OP3: each arm swings forward with
# the opposite leg (+l_sho_pitch moves the left hand back, +r_sho_pitch the right hand
# forward in the URDF).
JOINT_DIRECTION = dict(zip(JOINT_NAMES, (-1, -1, -1, -1, 1, 1, -1, -1, 1, 1, -1, 1, 1, -1)))

DEFAULT_PARAM = {
    'trajectory_step_s': 0.008,
    'init_x_offset': 0.0, 'init_y_offset': 0.0, 'init_z_offset': 0.025,
    'init_roll_offset': 0.0, 'init_pitch_offset': 0.0, 'init_yaw_offset': 0.0,
    'hip_pitch_offset': 20.0,
    'period_time': 400.0, 'dsp_ratio': 0.1, 'step_fb_ratio': 0.028,
    'x_move_amplitude': 0.0, 'y_move_amplitude': 0.0, 'z_move_amplitude': 0.02,
    'angle_move_amplitude': 0.0,
    'y_swap_amplitude': 0.025, 'z_swap_amplitude': 0.006,
    'pelvis_offset': 3.0, 'arm_swing_gain': 0.5,
    'balance_enable': False, 'balance_hip_roll_gain': 0.0, 'balance_knee_gain': 0.0,
    'balance_ankle_roll_gain': 0.0, 'balance_ankle_pitch_gain': 0.0,
}

WALKING_INIT_POSE, WALKING_READY, WALKING_ENABLE = 'WalkingInitPose', 'WalkingReady', 'WalkingEnable'
PHASE0, PHASE1, PHASE2, PHASE3 = 0, 1, 2, 3


def w_sin(time, period, period_shift, mag, mag_shift):
    return mag * math.sin(2 * math.pi / period * time - period_shift) + mag_shift


def min_jerk(x0, x1, t, duration):
    s = min(max(t / duration, 0.0), 1.0)
    return x0 + (x1 - x0) * (10 * s ** 3 - 15 * s ** 4 + 6 * s ** 5)


class WalkingParam:
    """walking_param_ of the OP3 module, in SI units (m, s, rad)."""

    def __init__(self, p: dict):
        d = math.radians
        self.trajectory_step_s = float(p['trajectory_step_s'])
        self.init_x_offset = float(p['init_x_offset'])
        self.init_y_offset = float(p['init_y_offset'])
        self.init_z_offset = float(p['init_z_offset'])
        self.init_roll_offset = d(float(p['init_roll_offset']))
        self.init_pitch_offset = d(float(p['init_pitch_offset']))
        self.init_yaw_offset = d(float(p['init_yaw_offset']))
        self.hip_pitch_offset = d(float(p['hip_pitch_offset']))
        self.period_time = float(p['period_time']) * 0.001
        self.dsp_ratio = float(p['dsp_ratio'])
        self.step_fb_ratio = float(p['step_fb_ratio'])
        self.x_move_amplitude = float(p['x_move_amplitude'])
        self.y_move_amplitude = float(p['y_move_amplitude'])
        self.z_move_amplitude = float(p['z_move_amplitude'])
        self.angle_move_amplitude = d(float(p['angle_move_amplitude']))
        self.y_swap_amplitude = float(p['y_swap_amplitude'])
        self.z_swap_amplitude = float(p['z_swap_amplitude'])
        self.pelvis_offset = d(float(p['pelvis_offset']))
        self.arm_swing_gain = float(p['arm_swing_gain'])
        self.balance_enable = bool(p['balance_enable'])
        self.balance_hip_roll_gain = float(p['balance_hip_roll_gain'])
        self.balance_knee_gain = float(p['balance_knee_gain'])
        self.balance_ankle_roll_gain = float(p['balance_ankle_roll_gain'])
        self.balance_ankle_pitch_gain = float(p['balance_ankle_pitch_gain'])


class JointPosition:
    """Present and goal position of one joint [rad]."""

    def __init__(self, present_position=0.0, goal_position=0.0):
        self.present_position = present_position
        self.goal_position = goal_position


class WalkingEngine:
    def __init__(self, param: dict = None, init_position=None):
        self.raw_param = dict(DEFAULT_PARAM)
        self.raw_param.update(param or {})
        self.walking_param = WalkingParam(self.raw_param)
        self.control_cycle = self.walking_param.trajectory_step_s
        self.ik = LegIK()

        # initialize()
        self.init_position = list(init_position) if init_position is not None else [0.0] * 14
        self.walking_state = WALKING_ENABLE     # onModuleEnable()
        self.previous_x_move_amplitude = 0.0
        self.x_swap_phase_shift = math.pi
        self.x_swap_amplitude_shift = 0.0
        self.x_move_phase_shift = math.pi / 2
        self.x_move_amplitude_shift = 0.0
        self.y_swap_phase_shift = 0.0
        self.y_swap_amplitude_shift = 0.0
        self.y_move_phase_shift = math.pi / 2
        self.z_swap_phase_shift = math.pi * 3 / 2
        self.z_move_phase_shift = math.pi / 2
        self.a_move_phase_shift = math.pi / 2
        self.ctrl_running = False
        self.real_running = False
        self.time = 0.0
        self.phase = PHASE0
        self.body_swing_y = self.body_swing_z = 0.0
        self.init_pose_traj = None
        self.init_pose_count = 0
        self.target_position = [0.0] * 14
        self.goal_position = [0.0] * 14
        self.last_ok = True
        self.foot_targets = None    # (right ep, left ep) of the last cycle, for debugging/odometry
        self.pelvis_offsets = (0.0, 0.0)    # (right, left) hip roll bias of the last cycle
        self.update_time_param()
        self.update_movement_param()
        self.update_pose_param()

    # ------------------------------------------------------- parameters
    def set_walking_param(self, param: dict):
        """walkingParameterCallback(): replace the parameters. Time parameters take effect
        at the next phase boundary, amplitudes at the next foot apex, offsets immediately."""
        self.raw_param.update(param)
        self.walking_param = WalkingParam(self.raw_param)

    def get_walking_param(self) -> dict:
        return dict(self.raw_param)

    def update_time_param(self):
        wp = self.walking_param
        self.period_time = wp.period_time
        self.dsp_ratio = wp.dsp_ratio
        self.ssp_ratio = 1 - self.dsp_ratio

        self.x_swap_period_time = self.period_time / 2
        self.x_move_period_time = self.period_time * self.ssp_ratio
        self.y_swap_period_time = self.period_time
        self.y_move_period_time = self.period_time * self.ssp_ratio
        self.z_swap_period_time = self.period_time / 2
        self.z_move_period_time = self.period_time * self.ssp_ratio / 2
        self.a_move_period_time = self.period_time * self.ssp_ratio

        self.ssp_time = self.period_time * self.ssp_ratio
        self.l_ssp_start_time = (1 - self.ssp_ratio) * self.period_time / 4
        self.l_ssp_end_time = (1 + self.ssp_ratio) * self.period_time / 4
        self.r_ssp_start_time = (3 - self.ssp_ratio) * self.period_time / 4
        self.r_ssp_end_time = (3 + self.ssp_ratio) * self.period_time / 4

        self.phase1_time = (self.l_ssp_start_time + self.l_ssp_end_time) / 2
        self.phase2_time = (self.l_ssp_end_time + self.r_ssp_start_time) / 2
        self.phase3_time = (self.r_ssp_start_time + self.r_ssp_end_time) / 2

        self.pelvis_offset = wp.pelvis_offset
        self.pelvis_swing = self.pelvis_offset * 0.35
        self.arm_swing_gain = wp.arm_swing_gain

    def update_movement_param(self):
        wp = self.walking_param
        # Forward/Back
        self.x_move_amplitude = wp.x_move_amplitude
        self.x_swap_amplitude = wp.x_move_amplitude * wp.step_fb_ratio
        if self.previous_x_move_amplitude == 0:
            self.x_move_amplitude *= 0.5
            self.x_swap_amplitude *= 0.5

        # Right/Left
        self.y_move_amplitude = wp.y_move_amplitude / 2
        self.y_move_amplitude_shift = abs(self.y_move_amplitude)
        self.y_swap_amplitude = wp.y_swap_amplitude + self.y_move_amplitude_shift * 0.04

        self.z_move_amplitude = wp.z_move_amplitude / 2
        self.z_move_amplitude_shift = self.z_move_amplitude / 2
        self.z_swap_amplitude = wp.z_swap_amplitude
        self.z_swap_amplitude_shift = self.z_swap_amplitude

        # Direction
        self.a_move_amplitude = wp.angle_move_amplitude / 2
        self.a_move_amplitude_shift = abs(self.a_move_amplitude)

    def update_pose_param(self):
        wp = self.walking_param
        self.x_offset = wp.init_x_offset
        self.y_offset = wp.init_y_offset
        self.z_offset = wp.init_z_offset
        self.r_offset = wp.init_roll_offset
        self.p_offset = wp.init_pitch_offset
        self.a_offset = wp.init_yaw_offset
        self.hip_pitch_offset = wp.hip_pitch_offset

    # ------------------------------------------------------- commands
    def start(self):
        self.ctrl_running = True
        self.real_running = True

    def stop(self):
        self.ctrl_running = False

    def is_running(self) -> bool:
        return self.real_running or self.walking_state == WALKING_INIT_POSE

    def walk_finish(self) -> bool:
        return not self.is_running()

    def get_time_(self) -> float:
        return self.time

    def standing_pose(self) -> dict:
        """Joint angles of the standing pose (gait time 0, no stepping) for the current
        parameters. Moving there before start() avoids OP3's slow move to the initial pose.
        The step amplitudes are set to 0: raw_param keeps those of the last walking command
        after the robot stopped, and they would put one foot forward and twist the legs."""
        e = WalkingEngine(dict(self.raw_param, x_move_amplitude=0.0, y_move_amplitude=0.0,
                               angle_move_amplitude=0.0), self.init_position)
        e.walking_state = WALKING_READY
        _, _, js = e.run({})
        return {name: j.goal_position for name, j in js.items()}

    # ------------------------------------------------------- control cycle
    def run(self, present: dict, gyro=(0.0, 0.0)):
        """One control cycle (process()). `present` maps joint name -> JointPosition (or
        float), the angles the servos were last commanded to. `gyro` = (gyro_x, gyro_y)
        in rad/s for the balance feedback. Returns (max joint change [deg], gait time after
        this cycle [s], {name: JointPosition with goal_position})."""
        time_unit = self.control_cycle
        err_max = 0.0
        if self.walking_state == WALKING_INIT_POSE:
            # as in OP3, goal_position is not refreshed here: max move is measured from the
            # start of the trajectory
            x0, x1, duration, steps = self.init_pose_traj
            t = self.init_pose_count * time_unit
            self.target_position = [min_jerk(a, b, t, duration) for a, b in zip(x0, x1)]
            self.init_pose_count += 1
            if self.init_pose_count >= steps:
                self.walking_state = WALKING_READY
            err_max = max(abs(a - b) for a, b in zip(self.target_position, self.goal_position)) * 180 / math.pi
        elif self.walking_state in (WALKING_READY, WALKING_ENABLE):
            for name, i in JOINT_INDEX.items():
                if name in present:
                    p = present[name]
                    self.goal_position[i] = p.present_position if hasattr(p, 'present_position') else float(p)
            self.process_phase(time_unit)
            angle = [0.0] * 14
            self.last_ok = self.compute_leg_angle(angle)
            self.compute_arm_angle(angle)
            balance_angle = self.sensory_feedback(-gyro[0], -gyro[1])

            err_total = 0.0
            for idx in range(14):
                if not self.last_ok and idx < 12:
                    goal = self.goal_position[idx]
                else:
                    goal = self.init_position[idx] + angle[idx] + balance_angle[idx]
                self.target_position[idx] = goal
                err = abs(goal - self.goal_position[idx]) * 180 / math.pi
                err_max = max(err_max, err)
                err_total += err

            if self.walking_state == WALKING_ENABLE and err_total > 5.0:
                # slow move from the present pose to the first gait pose (minimum jerk)
                mov_time = max(int(err_max / 30), 1)
                steps = int(mov_time / time_unit) + 1
                self.init_pose_traj = (list(self.goal_position), list(self.target_position), mov_time, steps)
                self.init_pose_count = 0
                self.target_position = list(self.goal_position)
                self.walking_state = WALKING_INIT_POSE
            else:
                self.walking_state = WALKING_READY

        joint_state = {name: JointPosition(self.goal_position[i], self.target_position[i])
                       for name, i in JOINT_INDEX.items()}

        if self.real_running:
            self.time += time_unit
            if self.time >= self.period_time:
                self.time = 0
                self.previous_x_move_amplitude = self.walking_param.x_move_amplitude * 0.5
        return err_max, self.time, joint_state

    def process_phase(self, time_unit):
        wp = self.walking_param
        if self.time == 0:
            self.update_time_param()
            self.phase = PHASE0
            if not self.ctrl_running:
                if self.x_move_amplitude == 0 and self.y_move_amplitude == 0 and self.a_move_amplitude == 0:
                    self.real_running = False
                else:
                    wp.x_move_amplitude = 0
                    wp.y_move_amplitude = 0
                    wp.angle_move_amplitude = 0
                    self.previous_x_move_amplitude = 0
        elif self.phase1_time - time_unit / 2 <= self.time < self.phase1_time + time_unit / 2:
            # left foot at its highest point
            self.update_movement_param()
            self.phase = PHASE1
        elif self.phase2_time - time_unit / 2 <= self.time < self.phase2_time + time_unit / 2:
            # middle of the double support phase
            self.update_time_param()
            self.time = self.phase2_time
            self.phase = PHASE2
            if not self.ctrl_running:
                if self.x_move_amplitude == 0 and self.y_move_amplitude == 0 and self.a_move_amplitude == 0:
                    self.real_running = False
                    # OP3 keeps phase2_time; reset so that the next start begins with
                    # the left foot again. Same pose at both times.
                    self.time = 0
                else:
                    wp.x_move_amplitude = self.previous_x_move_amplitude
                    wp.y_move_amplitude = 0
                    wp.angle_move_amplitude = 0
        elif self.phase3_time - time_unit / 2 <= self.time < self.phase3_time + time_unit / 2:
            # right foot at its highest point
            self.update_movement_param()
            self.phase = PHASE3

    def _move(self, t, ref_time, amp, shift, period, phase_shift, extra=0.0):
        return w_sin(t, period, phase_shift + 2 * math.pi / period * ref_time + extra, amp, shift)

    def compute_leg_angle(self, leg_angle) -> bool:
        self.update_pose_param()
        t = self.time
        pi = math.pi

        swap_x = w_sin(t, self.x_swap_period_time, self.x_swap_phase_shift, self.x_swap_amplitude, self.x_swap_amplitude_shift)
        swap_y = w_sin(t, self.y_swap_period_time, self.y_swap_phase_shift, self.y_swap_amplitude, self.y_swap_amplitude_shift)
        swap_z = w_sin(t, self.z_swap_period_time, self.z_swap_phase_shift, self.z_swap_amplitude, self.z_swap_amplitude_shift)

        ls, le, rs, re = self.l_ssp_start_time, self.l_ssp_end_time, self.r_ssp_start_time, self.r_ssp_end_time
        xp, yp, zp, ap = self.x_move_period_time, self.y_move_period_time, self.z_move_period_time, self.a_move_period_time
        xs, ys, zs, as_ = self.x_move_phase_shift, self.y_move_phase_shift, self.z_move_phase_shift, self.a_move_phase_shift
        xa, xas = self.x_move_amplitude, self.x_move_amplitude_shift
        ya, yas = self.y_move_amplitude, self.y_move_amplitude_shift
        za, zas = self.z_move_amplitude, self.z_move_amplitude_shift
        aa, aas = self.a_move_amplitude, self.a_move_amplitude_shift
        m = self._move

        # (time at which x/y/yaw are evaluated, reference time, extra phase) for each
        # interval: frozen at the interval borders during double support
        if t <= ls:            # right support (DSP)
            tl = tr = ls; ref, extra = ls, 0.0
            lz_t, lz_ref, rz_t, rz_ref = ls, ls, rs, rs
        elif t <= le:          # left foot swing
            tl = tr = t; ref, extra = ls, 0.0
            lz_t, lz_ref, rz_t, rz_ref = t, ls, rs, rs
        elif t <= rs:          # DSP
            tl = tr = le; ref, extra = ls, 0.0
            lz_t, lz_ref, rz_t, rz_ref = le, ls, rs, rs
        elif t <= re:          # right foot swing
            tl = tr = t; ref, extra = rs, pi
            lz_t, lz_ref, rz_t, rz_ref = le, ls, t, rs
        else:                  # DSP
            tl = tr = re; ref, extra = rs, pi
            lz_t, lz_ref, rz_t, rz_ref = le, ls, re, rs

        left = [m(tl, ref, xa, xas, xp, xs, extra), m(tl, ref, ya, yas, yp, ys, extra),
                m(lz_t, lz_ref, za, zas, zp, zs), m(tl, ref, aa, aas, ap, as_, extra)]
        right = [m(tr, ref, -xa, -xas, xp, xs, extra), m(tr, ref, -ya, -yas, yp, ys, extra),
                 m(rz_t, rz_ref, za, zas, zp, zs), m(tr, ref, -aa, -aas, ap, as_, extra)]

        if ls < t <= le:
            pelvis_offset_l = m(t, ls, self.pelvis_swing / 2, self.pelvis_swing / 2, zp, zs)
            pelvis_offset_r = m(t, ls, -self.pelvis_offset / 2, -self.pelvis_offset / 2, zp, zs)
        elif rs < t <= re:
            pelvis_offset_l = m(t, rs, self.pelvis_offset / 2, self.pelvis_offset / 2, zp, zs)
            pelvis_offset_r = m(t, rs, -self.pelvis_swing / 2, -self.pelvis_swing / 2, zp, zs)
        else:
            pelvis_offset_l = pelvis_offset_r = 0.0

        leg_length = self.ik.leg_length
        ep_r = [swap_x + right[0] + self.x_offset,
                swap_y + right[1] - self.y_offset / 2,
                swap_z + right[2] + self.z_offset - leg_length,
                -self.r_offset / 2,
                self.p_offset,
                right[3] - self.a_offset / 2]
        ep_l = [swap_x + left[0] + self.x_offset,
                swap_y + left[1] + self.y_offset / 2,
                swap_z + left[2] + self.z_offset - leg_length,
                self.r_offset / 2,
                self.p_offset,
                left[3] + self.a_offset / 2]
        self.foot_targets = (ep_r, ep_l)

        if t <= le:
            self.body_swing_y, self.body_swing_z = -ep_l[1], ep_l[2]
        else:
            self.body_swing_y, self.body_swing_z = -ep_r[1], ep_r[2]
        self.body_swing_z -= leg_length

        for side, ep, start in (('r', ep_r, 0), ('l', ep_l, 6)):
            # trunk lean: rotate the foot targets about the hip axis (soles stay flat)
            ep = self._pitch_targets(ep, -self.hip_pitch_offset)
            q, ok = self.ik.solve(side, *ep[:3], *ep[3:])
            if not ok:
                return False
            leg_angle[start:start + 6] = q

        self.pelvis_offsets = (pelvis_offset_r, pelvis_offset_l)
        leg_angle[JOINT_INDEX['r_hip_roll']] += JOINT_DIRECTION['r_hip_roll'] * pelvis_offset_r
        leg_angle[JOINT_INDEX['l_hip_roll']] += JOINT_DIRECTION['l_hip_roll'] * pelvis_offset_l
        return True

    @staticmethod
    def _pitch_targets(ep, angle):
        """Foot target rotated about the y axis through the hip centres (trunk lean)."""
        Ry = rot_y(angle)
        p = Ry @ ep[:3]
        R = Ry @ rpy_to_matrix(*ep[3:])
        roll = math.atan2(R[2, 1], R[2, 2])
        pitch = math.atan2(-R[2, 0], math.hypot(R[2, 1], R[2, 2]))
        yaw = math.atan2(R[1, 0], R[0, 0])
        return [p[0], p[1], p[2], roll, pitch, yaw]

    def compute_arm_angle(self, angle):
        i_r, i_l = JOINT_INDEX['r_sho_pitch'], JOINT_INDEX['l_sho_pitch']
        if self.x_move_amplitude == 0:
            angle[i_r] = angle[i_l] = 0.0
        else:
            gain = self.x_move_amplitude * self.arm_swing_gain * 1000
            angle[i_r] = math.radians(w_sin(self.time, self.period_time, math.pi * 1.5, -gain, 0)
                                      * JOINT_DIRECTION['r_sho_pitch'])
            angle[i_l] = math.radians(w_sin(self.time, self.period_time, math.pi * 1.5, gain, 0)
                                      * JOINT_DIRECTION['l_sho_pitch'])

    def sensory_feedback(self, rl_gyro_err, fb_gyro_err):
        """Gyro-proportional joint corrections (OP3 sensoryFeedback). Not tested on AiNex:
        gyro axes and signs must be checked on the robot before enabling."""
        balance = [0.0] * 14
        wp = self.walking_param
        if not wp.balance_enable:
            return balance
        g = 0.05
        d, i = JOINT_DIRECTION, JOINT_INDEX
        for s in 'rl':
            balance[i[f'{s}_hip_roll']] = d[f'{s}_hip_roll'] * g * rl_gyro_err * wp.balance_hip_roll_gain
            balance[i[f'{s}_knee']] = -d[f'{s}_knee'] * g * fb_gyro_err * wp.balance_knee_gain
            balance[i[f'{s}_ank_pitch']] = -d[f'{s}_ank_pitch'] * g * fb_gyro_err * wp.balance_ankle_pitch_gain
            balance[i[f'{s}_ank_roll']] = -d[f'{s}_ank_roll'] * g * rl_gyro_err * wp.balance_ankle_roll_gain
        return balance


__all__ = ['WalkingEngine', 'JointPosition', 'JOINT_NAMES', 'JOINT_INDEX', 'JOINT_DIRECTION',
           'DEFAULT_PARAM', 'LEG_JOINTS']
