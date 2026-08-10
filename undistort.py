"""
Visualize a camera calibration by undistorting sample images.

Reads the json written by calibrate_camera.py (either PINHOLE or FISHEYE) and writes
side-by-side original/undistorted comparisons so you can eyeball the result.

What to look for: straight lines in the world - ceiling beams, table edges, door frames -
should come out straight in the undistorted image. If they still bow, the distortion
coefficients are off. Bowing that reverses direction (barrel becomes pincushion) means
the calibration overshot.

Usage:
    python undistort.py -c config/gopro_intrinsics_fisheye.json -i data/intrinsics/images
    python undistort.py -c config/... -i data/... --balance 1.0    # keep more FOV
    python undistort.py -c config/... -i data/... --ignore_aspect  # see the umi parser bug

Notes:
- --balance (fisheye only) trades field of view against black border: 0.0 crops to a
  clean rectangle, 1.0 keeps everything and leaves curved black edges.
- --ignore_aspect reproduces what cv_utils.parse_fisheye_intrinsics does, which builds K
  with a single focal length on both axes and ignores aspect_ratio. If your calibration
  has aspect_ratio != 1 the result will be visibly wrong - that is the point.
- --unsqueeze corrects an anamorphic stretch by resampling to square pixels.
"""

import json
import pathlib

import numpy as np
import cv2 as cv
import click

IMAGE_EXTENSIONS = ('.jpg', '.jpeg', '.png', '.bmp', '.tif', '.tiff')


def load_calibration(path, ignore_aspect=False):
    """Returns (K, D, (w, h), intrinsic_type)."""
    with open(path, 'r') as f:
        data = json.load(f)

    w = int(data['image_width'])
    h = int(data['image_height'])
    intr = data['intrinsics']
    itype = data['intrinsic_type']

    if itype == 'FISHEYE':
        f_len = intr['focal_length']
        aspect = intr.get('aspect_ratio', 1.0)
        fx = f_len
        # calibrate_camera.py stores focal_length=fx and aspect_ratio=fy/fx
        fy = f_len if ignore_aspect else f_len * aspect
        K = np.array([[fx, 0, intr['principal_pt_x']],
                      [0, fy, intr['principal_pt_y']],
                      [0, 0, 1]], dtype=np.float64)
        D = np.array([[intr['radial_distortion_1']],
                      [intr['radial_distortion_2']],
                      [intr['radial_distortion_3']],
                      [intr['radial_distortion_4']]], dtype=np.float64)
    elif itype == 'PINHOLE':
        K = np.array([[intr['focal_length_x'], intr['skew'], intr['principal_pt_x']],
                      [0, intr['focal_length_y'], intr['principal_pt_y']],
                      [0, 0, 1]], dtype=np.float64)
        D = np.array(intr['radial_distortion'], dtype=np.float64).reshape(1, -1)
    else:
        raise ValueError(f'Unknown intrinsic_type: {itype}')

    return K, D, (w, h), itype


def label(img, text):
    """Caption across the top of an image, on a dark strip so it stays readable."""
    out = img.copy()
    bar_h = max(36, img.shape[0] // 22)
    cv.rectangle(out, (0, 0), (img.shape[1], bar_h), (0, 0, 0), -1)
    scale = bar_h / 36.0
    cv.putText(out, text, (12, int(bar_h * 0.72)), cv.FONT_HERSHEY_SIMPLEX,
               0.8 * scale, (255, 255, 255), max(1, int(2 * scale)), cv.LINE_AA)
    return out


@click.command()
@click.option('-c', '--calibration', required=True, help='Intrinsics json to visualize')
@click.option('-i', '--image_dir', required=True, help='Directory of images to undistort')
@click.option('-o', '--output_dir', default='data/undistort_preview',
              help='Where to write the comparison images')
@click.option('-n', '--num_images', default=6, type=int,
              help='How many images to sample, evenly spaced through the directory')
@click.option('--out_fov', default=120.0, type=float,
              help='Fisheye: horizontal FOV of the undistorted image, degrees')
@click.option('--alpha', default=0.0, type=float,
              help='Pinhole only: getOptimalNewCameraMatrix alpha, 0 crops, 1 keeps all')
@click.option('--ignore_aspect', is_flag=True,
              help='Fisheye: use one focal length for both axes, like the umi parser')
@click.option('--side_by_side/--separate', default=True,
              help='Write original|undistorted pairs, or just the undistorted image')
@click.option('--clean/--keep', default=True,
              help='Remove previews from earlier runs first (default), or leave them')
def main(calibration, image_dir, output_dir, num_images, out_fov, alpha,
         ignore_aspect, side_by_side, clean):
    K, D, dim, itype = load_calibration(calibration, ignore_aspect=ignore_aspect)
    fx, fy = K[0, 0], K[1, 1]
    print(f'{itype} calibration from {calibration}')
    print(f'  calibrated at {dim[0]}x{dim[1]}')
    print(f'  fx={fx:.2f} fy={fy:.2f}  (fx/fy={fx/fy:.4f})')
    print(f'  cx={K[0, 2]:.2f} cy={K[1, 2]:.2f}')
    print(f'  D={D.ravel()}')
    if ignore_aspect:
        print('  NOTE: --ignore_aspect is on, fy forced to fx')

    image_dir = pathlib.Path(image_dir).expanduser().absolute()
    paths = sorted(p for p in image_dir.iterdir()
                   if p.suffix.lower() in IMAGE_EXTENSIONS)
    assert len(paths) > 0, f'No images in {image_dir}'
    # evenly spaced sample so the preview spans the whole capture, not just the start
    idx = np.linspace(0, len(paths) - 1, min(num_images, len(paths))).astype(int)
    paths = [paths[i] for i in sorted(set(idx.tolist()))]

    output_dir = pathlib.Path(output_dir).expanduser().absolute()
    output_dir.mkdir(parents=True, exist_ok=True)

    # A run with different settings writes a different subset of filenames, so previews
    # from an earlier run survive alongside the new ones and are easily mistaken for
    # current output. Clear them unless asked not to.
    stale = sorted(output_dir.glob('undistort_*.jpg'))
    if stale:
        if clean:
            for p in stale:
                p.unlink()
            print(f'Removed {len(stale)} preview(s) from a previous run.')
        else:
            print(f'WARNING: {len(stale)} preview(s) from a previous run are still '
                  'here and may have been made with different settings.')

    # Build the undistortion maps once; every image shares the same camera.
    out_size = dim
    if itype == 'FISHEYE':
        # cv.fisheye.estimateNewCameraMatrixForUndistortRectify collapses to a
        # near-zero focal length on lenses this wide (a rectilinear image of a ~180
        # degree field is infinitely large), so build the output camera from a chosen
        # field of view instead. Equal focal lengths also mean the output has square
        # pixels, which undoes any anamorphic stretch in the source.
        f_out = (out_size[0] / 2.0) / np.tan(np.deg2rad(out_fov) / 2.0)
        new_K = np.array([[f_out, 0, out_size[0] / 2.0],
                          [0, f_out, out_size[1] / 2.0],
                          [0, 0, 1]], dtype=np.float64)
        map1, map2 = cv.fisheye.initUndistortRectifyMap(
            K, D, np.eye(3), new_K, out_size, cv.CV_16SC2)
        v_fov = 2 * np.degrees(np.arctan((out_size[1] / 2.0) / f_out))
        print(f'\nOutput FOV: {out_fov:.1f} deg horizontal, {v_fov:.1f} deg vertical')
    else:
        new_K, _ = cv.getOptimalNewCameraMatrix(K, D, dim, alpha, dim)
        map1, map2 = cv.initUndistortRectifyMap(
            K, D, np.eye(3), new_K, out_size, cv.CV_16SC2)

    print(f'\nOutput camera matrix:\n{new_K}')
    print(f'Output size: {out_size[0]}x{out_size[1]}')
    print(f'\nWriting {len(paths)} preview(s) to {output_dir}')

    for path in paths:
        img = cv.imread(str(path))
        if img is None:
            print(f'  {path.name}: could not read, skipping')
            continue
        if (img.shape[1], img.shape[0]) != dim:
            print(f'  {path.name}: is {img.shape[1]}x{img.shape[0]} but calibration is '
                  f'{dim[0]}x{dim[1]}, skipping')
            continue

        und = cv.remap(img, map1, map2, interpolation=cv.INTER_LINEAR,
                       borderMode=cv.BORDER_CONSTANT)

        if side_by_side:
            # pad to equal height so the two panels sit next to each other
            h = max(img.shape[0], und.shape[0])
            left = np.zeros((h, img.shape[1], 3), np.uint8)
            right = np.zeros((h, und.shape[1], 3), np.uint8)
            left[:img.shape[0]] = img
            right[:und.shape[0]] = und
            out = np.hstack([label(left, 'original (distorted)'),
                             label(right, f'undistorted [{itype.lower()}]')])
        else:
            out = und

        dst = output_dir.joinpath(f'undistort_{path.stem}.jpg')
        cv.imwrite(str(dst), out)
        print(f'  {path.name} -> {dst.name}')

    print('\nCheck straight edges (ceiling beams, table edges): they should be straight.')


if __name__ == "__main__":
    main()
