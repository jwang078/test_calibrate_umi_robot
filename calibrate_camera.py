"""
Camera intrinsics calibration from a folder of chessboard images.

Adapted from roboharvest/scripts/calibrate_camera.py, which sampled 60 key frames out
of a video. This takes a directory instead, so you can prune the set by hand before
solving. Every image in the directory is used - no subsampling.

Supports two lens models:
  --model pinhole   cv2.calibrateCamera,        writes "intrinsic_type": "PINHOLE"
  --model fisheye   cv2.fisheye.calibrate,      writes "intrinsic_type": "FISHEYE"

Use fisheye for a GoPro in Wide/SuperView. A pinhole fit to a fisheye image absorbs the
lens curvature into the focal lengths and drives fx and fy apart - if they disagree by
more than ~1% the model is wrong, regardless of how small the reprojection error looks.

Both write the same JSON schemas the umi pipeline already reads (see
scripts_data_processing/data_processing/utils/cv_utils.py: parse_fisheye_intrinsics).

Usage:
    python calibrate_camera.py -i data/intrinsics/images --model fisheye

To find images worth pruning, check the per-image reprojection error table it prints at
the end, and pass --draw_dir to dump the detected corners for eyeballing.
"""

import math
import pathlib
import json

import numpy as np
import cv2 as cv
import click

CHESSBOARD_SIZE = (8, 6)  # This is the number of internal corners in the chessboard
SQUARE_SIZE = 0.035  # 35mm, measured off the printed board

IMAGE_EXTENSIONS = ('.jpg', '.jpeg', '.png', '.bmp', '.tif', '.tiff')

DEFAULT_OUTPUT = {
    'pinhole': 'config/gopro_intrinsics_pinhole.json',
    'fisheye': 'config/gopro_intrinsics_fisheye.json',
}


@click.command()
@click.option('-i', '--image_dir', required=True,
              help='Directory containing the chessboard images')
@click.option('-o', '--output', default=None,
              help='Where to write the intrinsics json (default depends on --model)')
@click.option('--model', default='pinhole', type=click.Choice(['pinhole', 'fisheye']),
              help='Lens model. Use fisheye for GoPro Wide/SuperView.')
@click.option('--chessboard_size', default='8x6',
              help='Internal corners, WxH (default 8x6)')
@click.option('--square_size', default=SQUARE_SIZE, type=float,
              help='Chessboard square size in meters (default 0.035). Does not affect '
                   'the intrinsics -- they are invariant to a uniform scaling of the '
                   'object points -- but it is recorded and reused downstream.')
@click.option('--fps', default=60.0, type=float,
              help='Recorded into the json as metadata only')
@click.option('--draw_dir', default=None,
              help='If set, write images with detected corners drawn for inspection')
def main(image_dir, output, model, chessboard_size, square_size, fps, draw_dir):
    cb_w, cb_h = (int(x) for x in chessboard_size.lower().split('x'))
    chessboard = (cb_w, cb_h)
    n_corners = cb_w * cb_h

    image_dir = pathlib.Path(image_dir).expanduser().absolute()
    assert image_dir.is_dir(), f'Not a directory: {image_dir}'
    image_paths = sorted(
        p for p in image_dir.iterdir()
        if p.suffix.lower() in IMAGE_EXTENSIONS)
    assert len(image_paths) > 0, f'No images found in {image_dir}'

    if output is None:
        output = DEFAULT_OUTPUT[model]

    if draw_dir is not None:
        draw_dir = pathlib.Path(draw_dir).expanduser().absolute()
        draw_dir.mkdir(parents=True, exist_ok=True)

    # termination criteria
    criteria = (cv.TERM_CRITERIA_EPS + cv.TERM_CRITERIA_MAX_ITER, 30, 0.001)

    # prepare object points, like (0,0,0), (1,0,0), (2,0,0) ....,(6,5,0)
    # cv2.fisheye.calibrate wants each entry shaped (1, N, 3); the pinhole path is happy
    # with (N, 3), so build the fisheye shape and squeeze for pinhole.
    objp = np.zeros((1, n_corners, 3), np.float64)
    objp[0, :, :2] = np.mgrid[:chessboard[0], :chessboard[1]].T.reshape(-1, 2)
    objp *= square_size
    objp_pinhole = objp.reshape(n_corners, 3).astype(np.float32)

    # Arrays to store object points and image points from all the images.
    objpoints = []  # 3d point in real world space
    imgpoints = []  # 2d points in image plane.
    used_paths = []  # keeps the per-image error table aligned with the source files
    failed_paths = []

    image_size = None  # (w, h), must match across the whole set
    for i, path in enumerate(image_paths):
        img = cv.imread(str(path))
        if img is None:
            print(f'[{i+1}/{len(image_paths)}] {path.name}: could not read, skipping')
            failed_paths.append(path)
            continue

        gray = cv.cvtColor(img, cv.COLOR_BGR2GRAY)
        this_size = gray.shape[::-1]
        if image_size is None:
            image_size = this_size
        elif this_size != image_size:
            # calibrateCamera assumes a single camera model for the whole set
            raise ValueError(
                f'{path.name} is {this_size} but earlier images are {image_size}. '
                'All images must come from the same camera at the same resolution.')

        # Find the chess board corners
        ret, corners = cv.findChessboardCorners(gray, chessboard, None)

        # If found, add object points, image points (after refining them)
        if ret is True:
            corners2 = cv.cornerSubPix(gray, corners, (11, 11), (-1, -1), criteria)
            objpoints.append(objp if model == 'fisheye' else objp_pinhole)
            imgpoints.append(corners2.astype(np.float64)
                             if model == 'fisheye' else corners2)
            used_paths.append(path)
            print(f'[{i+1}/{len(image_paths)}] {path.name}: found')

            if draw_dir is not None:
                vis = img.copy()
                cv.drawChessboardCorners(vis, chessboard, corners2, ret)
                cv.imwrite(str(draw_dir.joinpath(path.name)), vis)
        else:
            failed_paths.append(path)
            print(f'[{i+1}/{len(image_paths)}] {path.name}: NO CORNERS')

    print(f'\nDetected the chessboard in {len(used_paths)}/{len(image_paths)} images.')
    if failed_paths:
        print(f'Failed on {len(failed_paths)} image(s):')
        for p in failed_paths:
            print(f'  {p.name}')
    assert len(used_paths) >= 3, (
        f'Only {len(used_paths)} usable image(s); need at least 3 (10+ recommended).')

    print(f'Calibrating camera ({model})...')
    if model == 'fisheye':
        # cv2.fisheye.calibrate estimates its own starting focal length from the image
        # SIZE, which assumes the image circle roughly fills the frame. A GoPro whose
        # circle is much smaller than 1920x1080 lands far enough off that the homography
        # in InitExtrinsics goes singular:
        #     (-215:Assertion failed) fabs(norm_u1) > 0 in function 'InitExtrinsics'
        # That reads like one bad view but is systematic -- every random subset fails.
        # So seed the focal length ourselves and pass CALIB_USE_INTRINSIC_GUESS. The
        # ladder covers plausible fisheye fields of view; the first that converges wins.
        fisheye_criteria = (
            cv.TERM_CRITERIA_EPS + cv.TERM_CRITERIA_MAX_ITER, 100, 1e-6)
        flags = (cv.fisheye.CALIB_RECOMPUTE_EXTRINSIC
                 + cv.fisheye.CALIB_FIX_SKEW
                 + cv.fisheye.CALIB_USE_INTRINSIC_GUESS)
        iw, ih = image_size
        radius = min(iw, ih) / 2.0  # conservative: circle at least fills the short axis

        def fisheye_solve(o_pts, i_pts, k_init):
            n = len(o_pts)
            K = k_init.copy()
            D = np.zeros((4, 1))
            rvecs = [np.zeros((1, 1, 3), dtype=np.float64) for _ in range(n)]
            tvecs = [np.zeros((1, 1, 3), dtype=np.float64) for _ in range(n)]
            return cv.fisheye.calibrate(o_pts, i_pts, image_size, K, D, rvecs, tvecs,
                                        flags, fisheye_criteria)

        k_init = None
        for fov_deg in (140, 150, 160, 130, 170, 120, 180):
            f0 = radius / math.radians(fov_deg / 2.0)  # equidistant: r = f * theta
            guess = np.array([[f0, 0, iw / 2.0], [0, f0, ih / 2.0], [0, 0, 1.0]])
            try:
                fisheye_solve(objpoints, imgpoints, guess)
            except cv.error:
                continue
            print(f'  seeded from fov~{fov_deg} deg (f0={f0:.1f})')
            k_init = guess
            break
        if k_init is None:
            raise SystemExit(
                'cv2.fisheye.calibrate failed at every seed focal length.\n'
                'Rerun with --draw_dir and check the detected corners -- if the grids '
                'look wrong the detections are bad, not the solver.')

        # Refit, dropping views whose reprojection error is far above the rest. One bad
        # detection drags the whole model, and fisheye.calibrate has no robust loss.
        for _ in range(6):
            _, mtx, dist, rvecs, tvecs = fisheye_solve(objpoints, imgpoints, k_init)
            errs = np.array([
                np.linalg.norm(
                    cv.fisheye.projectPoints(o, r, t, mtx, dist)[0].reshape(-1, 2)
                    - np.asarray(p).reshape(-1, 2), axis=1).mean()
                for o, p, r, t in zip(objpoints, imgpoints, rvecs, tvecs)])
            thr = max(2.0, float(np.median(errs)) * 3)
            good = errs <= thr
            if good.all() or int(good.sum()) < max(10, len(objpoints) // 4):
                break
            print(f'  dropping {int((~good).sum())} view(s) over {thr:.2f} px '
                  f'({int(good.sum())} left)')
            objpoints = [o for o, g in zip(objpoints, good) if g]
            imgpoints = [p for p, g in zip(imgpoints, good) if g]
            used_paths = [p for p, g in zip(used_paths, good) if g]
            k_init = mtx.copy()
    else:
        _, mtx, dist, rvecs, tvecs = cv.calibrateCamera(
            objpoints, imgpoints, image_size, None, None)

    # Compute reprojection error, per image so bad views can be pruned
    per_image_error = []
    mean_error = 0
    for i in range(len(objpoints)):
        if model == 'fisheye':
            imgpoints2, _ = cv.fisheye.projectPoints(
                objpoints[i], rvecs[i], tvecs[i], mtx, dist)
        else:
            imgpoints2, _ = cv.projectPoints(
                objpoints[i], rvecs[i], tvecs[i], mtx, dist)
        # shapes differ between the two backends; compare as flat (N,2)
        a = np.asarray(imgpoints[i], dtype=np.float64).reshape(-1, 2)
        b = np.asarray(imgpoints2, dtype=np.float64).reshape(-1, 2)
        error = cv.norm(a, b, cv.NORM_L2)/len(b)
        per_image_error.append((error, used_paths[i]))
        mean_error += error
    mean_error = mean_error/len(objpoints)

    fx, fy = mtx[0, 0], mtx[1, 1]
    print('Camera calibration complete.')
    print(f'Camera matrix:\n{mtx}')
    print(f'Distortion coefficients:\n{dist.ravel()}')
    print('Total error: {} pixels'.format(mean_error))

    # Square pixels mean fx == fy. A meaningful gap says the lens model is wrong,
    # which a small reprojection error will not reveal on its own.
    print(f'\nfx/fy = {fx/fy:.4f} ({abs(fx/fy - 1)*100:.2f}% apart)')
    if abs(fx/fy - 1) > 0.01:
        print('  WARNING: fx and fy disagree by more than 1%. For a square-pixel '
              'sensor this usually means the lens model is wrong for these images.')
        if model == 'pinhole':
            print('  If this is a GoPro in Wide/SuperView, rerun with --model fisheye.')

    print('\nPer-image reprojection error (worst first):')
    # Only flag an outlier when it is both well above the mean AND large in absolute
    # terms - on a good calibration everything is a fraction of a pixel, and flagging
    # 2x the mean there would just be noise.
    for error, path in sorted(per_image_error, key=lambda x: -x[0]):
        flag = ('  <-- consider pruning'
                if (error > 2 * mean_error and error > 0.5) else '')
        print(f'  {error:8.4f} px  {path.name}{flag}')

    if model == 'fisheye':
        # Schema per cv_utils.parse_fisheye_intrinsics: a single focal_length is used
        # for both axes of K, with aspect_ratio recorded alongside it.
        d = dist.ravel()
        intrinsics = {
            "final_reproj_error": mean_error,
            "fps": fps,
            "image_height": int(image_size[1]),
            "image_width": int(image_size[0]),
            "intrinsic_type": "FISHEYE",
            "intrinsics": {
                "aspect_ratio": fy / fx,
                "focal_length": fx,
                "principal_pt_x": mtx[0, 2],
                "principal_pt_y": mtx[1, 2],
                "radial_distortion_1": d[0],
                "radial_distortion_2": d[1],
                "radial_distortion_3": d[2],
                "radial_distortion_4": d[3],
                "skew": 0.0,
            },
            "nr_calib_images": len(used_paths),
            "stabelized": False
        }
    else:
        intrinsics = {
            "final_reproj_error": mean_error,
            "fps": fps,
            "image_height": int(image_size[1]),
            "image_width": int(image_size[0]),
            "intrinsic_type": "PINHOLE",
            "intrinsics": {
                "focal_length_x": fx,
                "focal_length_y": fy,
                "principal_pt_x": mtx[0, 2],
                "principal_pt_y": mtx[1, 2],
                "skew": mtx[0, 1],
                "radial_distortion": dist[0].tolist(),
            },
            "nr_calib_images": len(used_paths),
            "stabelized": False
        }

    output = pathlib.Path(output).expanduser().absolute()
    output.parent.mkdir(parents=True, exist_ok=True)
    with open(output, 'w') as f:
        json.dump(intrinsics, f, indent=4)
    print(f'\nWrote {output}')


if __name__ == "__main__":
    main()
