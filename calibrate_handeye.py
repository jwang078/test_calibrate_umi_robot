"""
Eye-in-hand extrinsics: solve for the camera pose in the gripper frame.

Consumes what extrinsics.py captured (images + poses.json) plus the fisheye intrinsics
from calibrate_camera.py, and runs cv2.calibrateHandEye.

Pipeline per image:
  chessboard corners -> cv2.fisheye.undistortPoints -> solvePnP  => tx_cam_target
  poses.json tx_base_tcp                                         => tx_base_gripper
  cv2.calibrateHandEye(gripper2base, target2cam)                 => tx_gripper_cam

Reuses umi.common.cv_util / umi.common.pose_util from the roboharvest checkout, and
follows the structure of universal_manipulation_interface/scripts/
calibrate_robot_world_hand_eye.py. That script solves the ArUco variant with
cv2.calibrateRobotWorldHandEye; this one is the chessboard eye-in-hand variant.

Validation: with a correct calibration the board never moves in the robot base frame, so
  tx_base_target = tx_base_gripper @ tx_gripper_cam @ tx_cam_target
must come out the same for every pose. The spread of that product is the residual
reported below, and it is the number that actually tells you if the result is good --
calibrateHandEye itself reports nothing.

Usage:
    python calibrate_handeye.py -i extrinsics_output \
        -ij config/gopro_intrinsics_fisheye.json \
        --chessboard_size 8x6 --square_size 0.035
"""

# %%
import os
import sys

# umi/diffusion_policy are not installed into the `umi` conda env, so put a checkout on
# the path. Override with UMI_ROOT=... to use a different one.
UMI_ROOT = os.environ.get('UMI_ROOT', '/home/amiga-bak/johnkim/roboharvest')
sys.path.append(UMI_ROOT)

# NOTE: numpy MUST be imported before anything that pulls in cv2 (see extrinsics.py).
import numpy as np

import json
import pathlib

import click
import cv2

from umi.common.cv_util import parse_fisheye_intrinsics
from umi.common.pose_util import pose_to_mat, mat_to_pose

# cv2.calibrateHandEye methods, cheap enough to run all of them and compare residuals
HAND_EYE_METHODS = {
    'TSAI': cv2.CALIB_HAND_EYE_TSAI,
    'PARK': cv2.CALIB_HAND_EYE_PARK,
    'HORAUD': cv2.CALIB_HAND_EYE_HORAUD,
    'ANDREFF': cv2.CALIB_HAND_EYE_ANDREFF,
    'DANIILIDIS': cv2.CALIB_HAND_EYE_DANIILIDIS,
}


def load_fisheye_intrinsics(intr_json_path):
    """
    parse_fisheye_intrinsics() hardcodes K = [[f,0,px],[0,f,py],[0,0,1]] and drops the
    "aspect_ratio" field entirely. That is fine for a GoPro with square pixels (its own
    docstring example has aspect_ratio 1.0027) but wrong for an anamorphic feed, so
    restore fy = f * aspect_ratio here.
    """
    json_data = json.load(open(intr_json_path, 'r'))
    intr = parse_fisheye_intrinsics(json_data)

    aspect_ratio = json_data['intrinsics'].get('aspect_ratio', 1.0)
    intr['K'][1, 1] = intr['K'][0, 0] * aspect_ratio
    if abs(aspect_ratio - 1.0) > 0.01:
        print(f'[info] aspect_ratio={aspect_ratio:.4f}: fy set to {intr["K"][1,1]:.2f} '
              f'(fx={intr["K"][0,0]:.2f}). umi.common.cv_util.parse_fisheye_intrinsics '
              f'would have used fx for both axes.')
    return intr


def rotation_angle_deg(R):
    return np.degrees(np.arccos(np.clip((np.trace(R) - 1) / 2, -1.0, 1.0)))


# %%
@click.command()
@click.option(
    '-i', '--input_dir', required=True,
    help='Output directory from extrinsics.py (contains images/ and poses.json)')
@click.option('-ij', '--intr_json', required=True,
              help='Fisheye intrinsics json from calibrate_camera.py')
@click.option('-o', '--output', default=None,
              help='Where to write the result json (default <input_dir>/handeye.json)')
@click.option('--chessboard_size', default='8x6', help='Internal corners, WxH')
@click.option('--square_size', default=0.035, type=float,
              help='Chessboard square size in meters (default 0.035, measured off the '
                   'printed board). Scales the translation directly.')
@click.option('--method', default=None, type=click.Choice(sorted(HAND_EYE_METHODS)),
              help='Force one solver instead of picking the best by residual')
@click.option('--drop_duplicates/--keep_duplicates', default=True,
              help='Drop poses that barely moved from the previous one; they add no '
                   'constraint but do add noise')
@click.option('--draw_dir', default=None,
              help='If set, write images with detected corners drawn for inspection')
def main(input_dir, intr_json, output, chessboard_size, square_size, method,
         drop_duplicates, draw_dir):
    cb_w, cb_h = (int(x) for x in chessboard_size.lower().split('x'))
    chessboard = (cb_w, cb_h)

    input_dir = pathlib.Path(input_dir).expanduser().absolute()
    image_dir = input_dir.joinpath('images')
    poses_path = input_dir.joinpath('poses.json')
    assert image_dir.is_dir(), f'No images/ in {input_dir}'
    assert poses_path.is_file(), f'No poses.json in {input_dir}'
    if output is None:
        output = input_dir.joinpath('handeye.json')
    if draw_dir is not None:
        draw_dir = pathlib.Path(draw_dir).expanduser().absolute()
        draw_dir.mkdir(parents=True, exist_ok=True)

    records = json.load(open(poses_path, 'r'))
    print(f'Loaded {len(records)} pose record(s) from {poses_path}')

    intr = load_fisheye_intrinsics(intr_json)
    K, D = intr['K'], intr['D']

    # object points, same convention as calibrate_camera.py
    objp = np.zeros((cb_w * cb_h, 3), np.float64)
    objp[:, :2] = np.mgrid[:cb_w, :cb_h].T.reshape(-1, 2)
    objp *= square_size

    criteria = (cv2.TERM_CRITERIA_EPS + cv2.TERM_CRITERIA_MAX_ITER, 30, 0.001)
    cb_flags = cv2.CALIB_CB_ADAPTIVE_THRESH | cv2.CALIB_CB_NORMALIZE_IMAGE

    tx_base_gripper = list()
    tx_cam_target = list()
    used = list()

    prev_mat = None
    for rec in records:
        name = rec['image']
        path = image_dir.joinpath(name)
        img = cv2.imread(str(path))
        if img is None:
            print(f'  {name}: could not read, skipping')
            continue

        gray = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)
        found, corners = cv2.findChessboardCorners(gray, chessboard, None, cb_flags)
        if not found:
            print(f'  {name}: NO CORNERS')
            continue
        corners = cv2.cornerSubPix(gray, corners, (11, 11), (-1, -1), criteria)

        this_mat = np.array(rec['tx_base_tcp'], dtype=np.float64)
        if drop_duplicates and prev_mat is not None:
            d_t = np.linalg.norm(this_mat[:3, 3] - prev_mat[:3, 3])
            d_r = rotation_angle_deg(prev_mat[:3, :3].T @ this_mat[:3, :3])
            if d_t < 0.005 and d_r < 2.0:
                print(f'  {name}: duplicate pose (moved {d_t*1000:.1f}mm, '
                      f'{d_r:.2f}deg), skipping')
                continue

        # Fisheye PnP: lift the distorted pixels to normalized rays first, then solve
        # with an identity camera. Passing K/D straight to solvePnP would apply the
        # pinhole distortion model to Kannala-Brandt coefficients.
        undist = cv2.fisheye.undistortPoints(
            corners.reshape(-1, 1, 2).astype(np.float64), K, D)
        ok, rvec, tvec = cv2.solvePnP(
            objp, undist.reshape(-1, 1, 2), np.eye(3), None,
            flags=cv2.SOLVEPNP_ITERATIVE)
        if not ok:
            print(f'  {name}: solvePnP failed')
            continue

        mat_cam_target = np.eye(4)
        mat_cam_target[:3, :3] = cv2.Rodrigues(rvec)[0]
        mat_cam_target[:3, 3] = tvec.squeeze()

        tx_base_gripper.append(this_mat)
        tx_cam_target.append(mat_cam_target)
        used.append(name)
        prev_mat = this_mat

        print(f'  {name}: ok, board at {np.linalg.norm(tvec):.3f} m')

        if draw_dir is not None:
            vis = img.copy()
            cv2.drawChessboardCorners(vis, chessboard, corners, found)
            cv2.imwrite(str(draw_dir.joinpath(name)), vis)

    n = len(used)
    print(f'\nUsable pose(s): {n}/{len(records)}')
    assert n >= 3, f'Need at least 3 usable poses, got {n} (10+ recommended).'

    R_g2b = [m[:3, :3] for m in tx_base_gripper]
    t_g2b = [m[:3, 3] for m in tx_base_gripper]
    R_t2c = [m[:3, :3] for m in tx_cam_target]
    t_t2c = [m[:3, 3] for m in tx_cam_target]

    methods = [method] if method else sorted(HAND_EYE_METHODS)
    results = dict()
    for name in methods:
        R_c2g, t_c2g = cv2.calibrateHandEye(
            R_g2b, t_g2b, R_t2c, t_t2c, method=HAND_EYE_METHODS[name])
        mat = np.eye(4)
        mat[:3, :3] = R_c2g
        mat[:3, 3] = t_c2g.squeeze()

        # the board must be stationary in the base frame across every pose
        boards = np.array([bg @ mat @ ct
                           for bg, ct in zip(tx_base_gripper, tx_cam_target)])
        pos_spread = float(np.linalg.norm(boards[:, :3, 3].std(axis=0)))
        mean_R = boards[0][:3, :3]
        rot_spread = float(np.mean([rotation_angle_deg(mean_R.T @ b[:3, :3])
                                    for b in boards]))
        results[name] = dict(mat=mat, pos_spread=pos_spread, rot_spread=rot_spread,
                             boards=boards)
        print(f'  {name:11s} board position spread {pos_spread*1000:7.2f} mm   '
              f'orientation spread {rot_spread:6.2f} deg')

    best = min(results, key=lambda k: results[k]['pos_spread'])
    r = results[best]
    mat = r['mat']
    pose = mat_to_pose(mat)

    print(f'\nBest method: {best}')
    print(f'tx_gripper_cam (camera pose in gripper frame):\n{mat}')
    print(f'  translation (m)   : {np.round(pose[:3], 5)}')
    print(f'  rotvec (rad)      : {np.round(pose[3:], 5)}')
    print(f'  board pos spread  : {r["pos_spread"]*1000:.2f} mm')
    print(f'  board rot spread  : {r["rot_spread"]:.2f} deg')

    print('\nPer-pose deviation of the board from its mean base-frame position:')
    mean_pos = r['boards'][:, :3, 3].mean(axis=0)
    devs = sorted(
        ((float(np.linalg.norm(b[:3, 3] - mean_pos)), nm)
         for b, nm in zip(r['boards'], used)), reverse=True)
    for dev, nm in devs:
        flag = '  <-- consider dropping' if dev > 3 * r['pos_spread'] else ''
        print(f'  {dev*1000:8.2f} mm  {nm}{flag}')

    result = {
        'tx_gripper_cam': mat.tolist(),
        'tx_cam_gripper': np.linalg.inv(mat).tolist(),
        'method': best,
        'board_position_spread_m': r['pos_spread'],
        'board_orientation_spread_deg': r['rot_spread'],
        'n_poses': n,
        'chessboard_size': [cb_w, cb_h],
        'square_size_m': square_size,
        'intrinsics_json': str(pathlib.Path(intr_json).absolute()),
        'images': used,
    }
    output = pathlib.Path(output).expanduser().absolute()
    output.parent.mkdir(parents=True, exist_ok=True)
    json.dump(result, open(output, 'w'), indent=2)
    print(f'\nWrote {output}')


# %%
if __name__ == '__main__':
    main()
