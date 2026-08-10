"""
Sanity-check the output of calibrate_handeye.py.

calibrateHandEye reports no error of its own, and the board-position spread that
calibrate_handeye.py prints is a summary number -- neither tells you *where* a bad
calibration goes wrong. This produces two views that do.

1. Reprojection overlay (--overlay_dir), one image per pose.
   Takes the mean board pose in the robot base frame, pushes it back through the
   hand-eye chain into each camera, and draws the result over the detected corners:

       tx_cam_target_pred = inv(tx_gripper_cam) @ inv(tx_base_gripper) @ tx_base_target_mean

   GREEN  = corners actually detected in the image
   RED    = corners predicted through the calibration
   Tight green/red agreement means the whole chain is consistent. A uniform shift on
   one pose usually means a bad robot pose; a scale mismatch that grows toward the
   image edge usually means the wrong square size or bad intrinsics.

2. 3D scene (--plot). Robot base frame, the gripper pose at each capture, the camera
   frame implied by tx_gripper_cam, and the board estimate from each pose. Use this to
   check the camera is mounted where you think it is -- a calibration can have a small
   residual and still be a mirrored or rotated solution.

Usage:
    python visualize_handeye.py -i extrinsics_output \
        -ij config/gopro_intrinsics_fisheye.json \
        --overlay_dir extrinsics_output/overlay --plot extrinsics_output/scene.png
"""

# %%
import os
import sys

UMI_ROOT = os.environ.get('UMI_ROOT', '/home/amiga-bak/johnkim/roboharvest')
sys.path.append(UMI_ROOT)

# NOTE: numpy MUST be imported before anything that pulls in cv2 (see extrinsics.py).
import numpy as np

import json
import pathlib

import click
import cv2
import matplotlib
matplotlib.use('Agg')  # headless; we only ever write files
import matplotlib.pyplot as plt
import scipy.spatial.transform as st

from umi.common.cv_util import parse_fisheye_intrinsics

# same aspect-ratio correction calibrate_handeye.py applies
from calibrate_handeye import load_fisheye_intrinsics


def draw_frame(ax, mat, length=0.05, alpha=1.0, label=None):
    """Draw a coordinate triad for a 4x4 pose, x/y/z as red/green/blue."""
    o = mat[:3, 3]
    for i, c in enumerate('rgb'):
        d = mat[:3, i] * length
        ax.plot(*zip(o, o + d), color=c, alpha=alpha, linewidth=1.5)
    if label:
        ax.text(*o, label, fontsize=7)


# %%
@click.command()
@click.option('-i', '--input_dir', required=True,
              help='Output directory from extrinsics.py')
@click.option('-ij', '--intr_json', required=True, help='Fisheye intrinsics json')
@click.option('-hj', '--handeye_json', default=None,
              help='Result of calibrate_handeye.py (default <input_dir>/handeye.json)')
@click.option('--overlay_dir', default=None,
              help='Write per-pose reprojection overlays here')
@click.option('--plot', default=None, help='Write the 3D scene png here')
def main(input_dir, intr_json, handeye_json, overlay_dir, plot):
    input_dir = pathlib.Path(input_dir).expanduser().absolute()
    image_dir = input_dir.joinpath('images')
    if handeye_json is None:
        handeye_json = input_dir.joinpath('handeye.json')

    he = json.load(open(handeye_json, 'r'))
    tx_gripper_cam = np.array(he['tx_gripper_cam'], dtype=np.float64)
    cb_w, cb_h = he['chessboard_size']
    square_size = he['square_size_m']
    chessboard = (cb_w, cb_h)
    print(f'{handeye_json}: {he["method"]}, {he["n_poses"]} poses, '
          f'{cb_w}x{cb_h} @ {square_size} m')

    intr = load_fisheye_intrinsics(intr_json)
    K, D = intr['K'], intr['D']

    records = {r['image']: r for r in json.load(open(input_dir.joinpath('poses.json')))}

    objp = np.zeros((cb_w * cb_h, 3), np.float64)
    objp[:, :2] = np.mgrid[:cb_w, :cb_h].T.reshape(-1, 2)
    objp *= square_size

    criteria = (cv2.TERM_CRITERIA_EPS + cv2.TERM_CRITERIA_MAX_ITER, 30, 0.001)
    cb_flags = cv2.CALIB_CB_ADAPTIVE_THRESH | cv2.CALIB_CB_NORMALIZE_IMAGE

    # re-detect on exactly the images the calibration used
    poses = list()
    for name in he['images']:
        img = cv2.imread(str(image_dir.joinpath(name)))
        gray = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)
        found, corners = cv2.findChessboardCorners(gray, chessboard, None, cb_flags)
        if not found:
            print(f'  {name}: no corners on re-detect, skipping')
            continue
        corners = cv2.cornerSubPix(gray, corners, (11, 11), (-1, -1), criteria)

        undist = cv2.fisheye.undistortPoints(
            corners.reshape(-1, 1, 2).astype(np.float64), K, D)
        _, rvec, tvec = cv2.solvePnP(
            objp, undist.reshape(-1, 1, 2), np.eye(3), None)
        tx_cam_target = np.eye(4)
        tx_cam_target[:3, :3] = cv2.Rodrigues(rvec)[0]
        tx_cam_target[:3, 3] = tvec.squeeze()

        tx_base_gripper = np.array(records[name]['tx_base_tcp'], dtype=np.float64)
        poses.append(dict(name=name, img=img, corners=corners,
                          tx_cam_target=tx_cam_target,
                          tx_base_gripper=tx_base_gripper,
                          tx_base_target=tx_base_gripper @ tx_gripper_cam @ tx_cam_target))

    assert poses, 'No usable poses'

    # mean board pose in the base frame; rotations averaged properly, not elementwise
    boards = np.array([p['tx_base_target'] for p in poses])
    mean_board = np.eye(4)
    mean_board[:3, 3] = boards[:, :3, 3].mean(axis=0)
    mean_board[:3, :3] = st.Rotation.from_matrix(boards[:, :3, :3]).mean().as_matrix()

    tx_cam_gripper = np.linalg.inv(tx_gripper_cam)

    print('\nPer-pose reprojection through the hand-eye chain:')
    all_err = list()
    for p in poses:
        pred = tx_cam_gripper @ np.linalg.inv(p['tx_base_gripper']) @ mean_board
        # cv2.fisheye.projectPoints requires contiguous rvec/tvec; slices of `pred`
        # are not, hence the explicit copies.
        rvec = np.ascontiguousarray(cv2.Rodrigues(np.ascontiguousarray(pred[:3, :3]))[0])
        tvec = np.ascontiguousarray(pred[:3, 3].reshape(3, 1))
        proj, _ = cv2.fisheye.projectPoints(
            np.ascontiguousarray(objp.reshape(-1, 1, 3)), rvec, tvec, K, D)
        proj = proj.reshape(-1, 2)
        det = p['corners'].reshape(-1, 2)
        err = np.linalg.norm(proj - det, axis=1)
        all_err.append(err)
        p['proj'] = proj
        print(f'  {p["name"]}  mean {err.mean():7.2f} px   max {err.max():7.2f} px')

    all_err = np.concatenate(all_err)
    print(f'\noverall: mean {all_err.mean():.2f} px, median {np.median(all_err):.2f} px, '
          f'max {all_err.max():.2f} px')
    print('(a well-calibrated eye-in-hand rig lands in the low single-digit pixels; '
          'tens of pixels means something upstream is wrong)')

    if overlay_dir is not None:
        overlay_dir = pathlib.Path(overlay_dir).expanduser().absolute()
        overlay_dir.mkdir(parents=True, exist_ok=True)
        for p in poses:
            vis = p['img'].copy()
            for (dx, dy), (px, py) in zip(p['corners'].reshape(-1, 2), p['proj']):
                cv2.circle(vis, (int(round(dx)), int(round(dy))), 6, (0, 255, 0), 2)
                cv2.drawMarker(vis, (int(round(px)), int(round(py))), (0, 0, 255),
                               cv2.MARKER_CROSS, 12, 2)
            e = np.linalg.norm(p['proj'] - p['corners'].reshape(-1, 2), axis=1)
            cv2.putText(vis, f'{p["name"]}  green=detected  red=predicted  '
                             f'mean {e.mean():.1f}px',
                        (30, 50), cv2.FONT_HERSHEY_SIMPLEX, 1.0, (0, 255, 255), 2)
            cv2.imwrite(str(overlay_dir.joinpath(p['name'])), vis)
        print(f'Wrote {len(poses)} overlay(s) to {overlay_dir}')

    if plot is not None:
        fig = plt.figure(figsize=(13, 6))

        ax = fig.add_subplot(121, projection='3d')
        draw_frame(ax, np.eye(4), length=0.12, label='base')
        for p in poses:
            draw_frame(ax, p['tx_base_gripper'], length=0.05, alpha=0.5)
            draw_frame(ax, p['tx_base_gripper'] @ tx_gripper_cam, length=0.05)
            g = p['tx_base_gripper'][:3, 3]
            c = (p['tx_base_gripper'] @ tx_gripper_cam)[:3, 3]
            ax.plot(*zip(g, c), color='k', linewidth=0.8, alpha=0.6)
        draw_frame(ax, mean_board, length=0.10, label='board')
        # board outline in the base frame
        corners3d = np.array([[0, 0, 0], [(cb_w-1)*square_size, 0, 0],
                              [(cb_w-1)*square_size, (cb_h-1)*square_size, 0],
                              [0, (cb_h-1)*square_size, 0], [0, 0, 0]])
        outline = (mean_board[:3, :3] @ corners3d.T).T + mean_board[:3, 3]
        ax.plot(outline[:, 0], outline[:, 1], outline[:, 2], 'm-', linewidth=2)
        ax.set_title('gripper (faded) + camera frames, base frame\n'
                     'black line = tx_gripper_cam offset')
        ax.set_xlabel('x'); ax.set_ylabel('y'); ax.set_zlabel('z')
        pts = np.vstack([boards[:, :3, 3],
                         np.array([p['tx_base_gripper'][:3, 3] for p in poses]),
                         np.zeros((1, 3))])
        c, r = pts.mean(axis=0), max(np.ptp(pts, axis=0).max(), 0.3) / 2
        for setter, v in ((ax.set_xlim, c[0]), (ax.set_ylim, c[1]), (ax.set_zlim, c[2])):
            setter(v - r, v + r)

        ax2 = fig.add_subplot(122)
        dev = (boards[:, :3, 3] - mean_board[:3, 3]) * 1000
        ax2.axhline(0, color='k', linewidth=0.8)
        for i, lbl in enumerate('xyz'):
            ax2.plot(dev[:, i], 'o-', label=f'{lbl} deviation')
        ax2.set_title('board origin in base frame, deviation from mean\n'
                      'flat lines near zero = consistent calibration')
        ax2.set_xlabel('pose index'); ax2.set_ylabel('mm')
        ax2.set_xticks(range(len(poses)))
        ax2.set_xticklabels([p['name'].split('.')[0] for p in poses],
                            rotation=45, fontsize=7)
        ax2.legend(); ax2.grid(alpha=0.3)

        plot = pathlib.Path(plot).expanduser().absolute()
        plot.parent.mkdir(parents=True, exist_ok=True)
        fig.tight_layout()
        fig.savefig(plot, dpi=130)
        print(f'Wrote {plot}')


# %%
if __name__ == '__main__':
    main()
