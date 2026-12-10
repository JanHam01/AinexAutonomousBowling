"""Plot of the hand relative to the cube during a grasp (grasp_node, parameter `plot`).

Three panels, x, y and z (world frame): the hand position minus the cube grasp point (cube
center + the grasp offset of the hand), actual (solid) and planned (the desired pose of the
trajectory, dashed). The gap between the two is the tracking error. pregrasp ends PREGRASP_BACK
behind the cube in x on purpose, approach ends at 0. Recorded from the first motion phase to the
end of `close` (after that the cube is in the hand and moves with it).

One PNG per grasp, file name <time>_<side>_<status>.png, and the data as .npz next to it.
"""
import os
import time

import numpy as np
import pinocchio as pin

AXES = (('x', '#257de0'), ('y', '#f47230'), ('z', '#00b894'))     # categorical slots 1-3
INK, INK_2, GRID, AXIS = '#191919', '#666666', '#e7e7e7', '#c2c2c2'
PHASE_SHADE = '#f3f3f3'


def tilt_twist(T_target: pin.SE3, T_hand: pin.SE3) -> tuple:
    """(tilt, twist) [deg] of the hand from the target orientation: angle between the closing
    axes (z), and the turn about the target closing axis."""
    z, z_t = T_hand.rotation[:, 2], T_target.rotation[:, 2]
    tilt = np.degrees(np.arccos(np.clip(z @ z_t, -1.0, 1.0)))
    twist = np.degrees(z_t @ pin.log3(T_target.rotation @ T_hand.rotation.T))
    return tilt, twist


class GraspRecorder:

    def __init__(self, out_dir: str):
        self.out_dir = os.path.expanduser(out_dir)
        self.reset()

    def reset(self):
        self.t, self.phase, self.p, self.p_d, self.tilt, self.twist = [], [], [], [], [], []
        self.T_grasp = None
        self.side = ''

    def start(self, T_grasp: pin.SE3, side: str):
        """A new grasp: T_grasp = cube center + grasp offset, with the planned hand orientation."""
        self.reset()
        self.T_grasp, self.side = T_grasp.copy(), side

    @property
    def active(self) -> bool:
        return self.T_grasp is not None

    def record(self, t: float, phase: str, T_hand: pin.SE3, T_d: pin.SE3):
        """One control step: actual hand pose T_hand and the desired pose T_d of the trajectory."""
        if not self.active:
            return
        g = self.T_grasp.translation
        self.t.append(t)
        self.phase.append(phase)
        self.p.append(T_hand.translation - g)
        self.p_d.append(T_d.translation - g)
        tilt, twist = tilt_twist(self.T_grasp, T_hand)
        self.tilt.append(tilt)
        self.twist.append(twist)

    def save(self, status: str) -> str:
        """Write the PNG and the .npz, stop recording. Returns the PNG path ('' if no data)."""
        if not self.active or not self.t:
            self.reset()
            return ''
        os.makedirs(self.out_dir, exist_ok=True)
        base = os.path.join(self.out_dir, f"{time.strftime('%Y%m%d_%H%M%S')}_{self.side}_{status}")
        t = np.array(self.t) - self.t[0]
        p, p_d = 1000 * np.array(self.p), 1000 * np.array(self.p_d)      # [mm]
        np.savez(base + '.npz', t=t, phase=np.array(self.phase), p=p, p_d=p_d,
                 tilt=np.array(self.tilt), twist=np.array(self.twist),
                 grasp=self.T_grasp.translation)
        self._plot(base + '.png', t, p, p_d, status)
        self.reset()
        return base + '.png'

    # ------------------------------------------------------------------ figure
    def _plot(self, path, t, p, p_d, status):
        """Three panels, x, y and z: hand - cube grasp point, actual (solid) and planned (dashed)."""
        import matplotlib
        matplotlib.use('Agg')
        import matplotlib.pyplot as plt
        from matplotlib.lines import Line2D

        fig, axs = plt.subplots(3, 1, figsize=(9, 8), sharex=True)
        phases = np.array(self.phase)
        edges = [0] + [i for i in range(1, len(phases)) if phases[i] != phases[i - 1]] + [len(t)]
        step = t[1] - t[0] if len(t) > 1 else 0.0
        approach = [i for i, ph in enumerate(phases) if ph == 'approach']
        i_end = approach[-1] if approach else len(t) - 1

        for i, (ax, (name, color)) in enumerate(zip(axs, AXES)):
            for k, (a, b) in enumerate(zip(edges[:-1], edges[1:])):
                if k % 2 == 0:
                    ax.axvspan(t[a], t[b - 1] + step, color=PHASE_SHADE, zorder=0, lw=0)
            ax.axhline(0, color=AXIS, lw=1)
            ax.plot(t, p_d[:, i], color=color, lw=1.2, ls='--')
            ax.plot(t, p[:, i], color=color, lw=2)
            ax.set_ylabel(f'{name}: hand − cube [mm]')
            ax.text(0.995, 0.04, f'{phases[i_end]} end: {p[i_end, i]:+.1f} mm, '
                                 f'max |actual − planned| {np.max(np.abs(p[:, i] - p_d[:, i])):.1f} mm',
                    transform=ax.transAxes, ha='right', va='bottom', fontsize=8, color=INK_2)
            ax.grid(color=GRID, lw=0.8)
            ax.set_axisbelow(True)
            for sp in ax.spines.values():
                sp.set_color(AXIS)
            ax.tick_params(colors=INK_2, labelsize=8)
        for a, b in zip(edges[:-1], edges[1:]):
            axs[0].text((t[a] + t[b - 1] + step) / 2, 1.01, phases[a], ha='center', va='bottom',
                        transform=axs[0].get_xaxis_transform(), fontsize=8, color=INK_2)
        axs[-1].set_xlabel('time from the start of the motion [s]')

        handles = [Line2D([], [], color=INK, lw=2, label='actual'),
                   Line2D([], [], color=INK, lw=1.2, ls='--', label='planned')]
        fig.legend(handles=handles, ncol=2, fontsize=8, frameon=False, loc='upper center',
                   bbox_to_anchor=(0.5, 0.935))
        g = self.T_grasp.translation
        fig.suptitle(f'{self.side} hand vs cube grasp point ({1000 * g[0]:.0f}, {1000 * g[1]:.0f}, '
                     f'{1000 * g[2]:.0f}) mm (world), {status}', fontsize=10, color=INK)
        fig.tight_layout(rect=(0, 0, 1, 0.92))
        fig.savefig(path, dpi=120)
        plt.close(fig)
