"""Visualize one episode of an eval replay buffer.

Usage:
    python vis_zarr.py <path/to/replay_buffer.zarr> --episode 9
    python vis_zarr.py <...> --episode -1          # last episode
    python vis_zarr.py <...> --episode 9 --save ep9.png

Plots, for the chosen episode:
  - 3D end-effector path, colored by whether the policy saw the gripper closed
  - xyz vs time, measured (solid) against commanded (dashed) -- lag and press-down show
    up as the gap between the two
  - gripper width, measured vs commanded, with the obs-threshold boundary marked
  - rotation (axis-angle) components vs time

The commanded curves come from data/action (the 7D env action: xyz | rotvec | grip_mm).
"""
import argparse
import os
import pathlib

import numpy as np   # before cv2/matplotlib, same ordering rule as everywhere else

import matplotlib
if not os.environ.get('DISPLAY'):
    matplotlib.use('Agg')
import matplotlib.pyplot as plt

import zarr

# obs binarization convention from eval_real_local.py: closed = 1 - width/80,
# thresholded. tasks/chili_can.yaml uses 0.10 -> boundary width 72 mm.
MAX_WIDTH_MM = 80.0
OBS_THRESHOLD = 0.10


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('zarr_path')
    ap.add_argument('--episode', type=int, default=-1,
                    help='episode index; negative counts from the end (default -1)')
    ap.add_argument('--save', default=None, help='write the figure here instead of/'
                    'as well as showing it')
    args = ap.parse_args()

    z = zarr.open(args.zarr_path, 'r')
    ends = np.asarray(z['meta/episode_ends'])
    n_ep = len(ends)
    ep = args.episode if args.episode >= 0 else n_ep + args.episode
    if not (0 <= ep < n_ep):
        raise SystemExit(f'episode {args.episode} out of range: this buffer holds '
                         f'{n_ep} episodes (0..{n_ep - 1}, or negative from the end)')
    s = int(ends[ep - 1]) if ep > 0 else 0
    e = int(ends[ep])

    pos = np.asarray(z['data/robot0_eef_pos'])[s:e]            # (T,3)
    rot = np.asarray(z['data/robot0_eef_rot_axis_angle'])[s:e] # (T,3)
    width = np.asarray(z['data/robot0_gripper_width']).reshape(-1)[s:e]
    act = np.asarray(z['data/action'])[s:e]                    # (T,7)
    ts = np.asarray(z['data/timestamp']).reshape(-1)[s:e]
    t = ts - ts[0]

    closed_obs = (1.0 - width / MAX_WIDTH_MM) > OBS_THRESHOLD
    boundary_mm = MAX_WIDTH_MM * (1.0 - OBS_THRESHOLD)

    print(f'episode {ep}/{n_ep - 1}: {e - s} steps, {t[-1]:.1f} s')
    print(f'  z: min {pos[:, 2].min():.3f}  max {pos[:, 2].max():.3f} m')
    print(f'  width: open plateau {width.max():.1f} mm, min {width.min():.1f} mm; '
          f'policy saw closed {closed_obs.mean() * 100:.0f}% of steps')
    if closed_obs.any():
        i0 = int(np.argmax(closed_obs))
        print(f'  first closed obs at t={t[i0]:.1f} s (z={pos[i0, 2]:.3f})')

    fig = plt.figure(figsize=(15, 9))
    fig.suptitle(f'{pathlib.Path(args.zarr_path).parent.name} - episode {ep} '
                 f'({e - s} steps, {t[-1]:.1f} s)')
    gs = fig.add_gridspec(3, 2, width_ratios=[1.15, 1])

    # --- 3D path, colored by the gripper obs the policy saw
    ax3 = fig.add_subplot(gs[:, 0], projection='3d')
    for m, color, label in ((~closed_obs, 'tab:blue', 'gripper open (obs 0)'),
                            (closed_obs, 'tab:red', 'gripper closed (obs 1)')):
        if m.any():
            ax3.scatter(pos[m, 0], pos[m, 1], pos[m, 2], s=6, c=color, label=label)
    ax3.plot(pos[:, 0], pos[:, 1], pos[:, 2], lw=0.5, c='gray', alpha=0.6)
    ax3.scatter(*pos[0], marker='^', s=90, c='green', label='start')
    ax3.scatter(*pos[-1], marker='s', s=90, c='black', label='end')
    ax3.set_xlabel('x [m]'); ax3.set_ylabel('y [m]'); ax3.set_zlabel('z [m]')
    ax3.legend(loc='upper left', fontsize=8)
    ax3.set_title('EEF path (base frame)')

    # --- xyz vs time, measured vs commanded
    axp = fig.add_subplot(gs[0, 1])
    for i, (lbl, c) in enumerate((('x', 'tab:red'), ('y', 'tab:green'),
                                  ('z', 'tab:blue'))):
        axp.plot(t, pos[:, i], c=c, label=f'{lbl} measured')
        axp.plot(t, act[:, i], c=c, ls='--', alpha=0.6, label=f'{lbl} commanded')
    axp.set_ylabel('position [m]'); axp.legend(fontsize=7, ncol=3); axp.grid(alpha=0.3)
    axp.set_title('position: measured (solid) vs commanded (dashed)')

    # --- gripper
    axg = fig.add_subplot(gs[1, 1], sharex=axp)
    axg.plot(t, width, c='tab:purple', label='measured width')
    axg.plot(t, act[:, 6], c='tab:purple', ls='--', alpha=0.6, label='commanded width')
    axg.axhline(boundary_mm, c='k', ls=':', lw=1,
                label=f'obs boundary {boundary_mm:.0f} mm (thr {OBS_THRESHOLD})')
    axg.fill_between(t, 0, MAX_WIDTH_MM + 5, where=closed_obs,
                     color='tab:red', alpha=0.08, label='policy saw closed')
    axg.set_ylabel('width [mm]'); axg.legend(fontsize=7); axg.grid(alpha=0.3)
    axg.set_title('gripper')

    # --- rotation
    axr = fig.add_subplot(gs[2, 1], sharex=axp)
    for i, (lbl, c) in enumerate((('rx', 'tab:red'), ('ry', 'tab:green'),
                                  ('rz', 'tab:blue'))):
        axr.plot(t, rot[:, i], c=c, label=f'{lbl} measured')
        axr.plot(t, act[:, 3 + i], c=c, ls='--', alpha=0.6)
    axr.set_ylabel('rotvec [rad]'); axr.set_xlabel('time [s]')
    axr.legend(fontsize=7, ncol=3); axr.grid(alpha=0.3)
    axr.set_title('rotation (axis-angle): measured vs commanded (dashed)')

    fig.tight_layout()
    save = args.save
    if save is None and matplotlib.get_backend().lower() == 'agg':
        save = f'vis_ep{ep}.png'
    if save:
        fig.savefig(save, dpi=110)
        print(f'saved {save}')
    if matplotlib.get_backend().lower() != 'agg':
        plt.show()


if __name__ == '__main__':
    main()
