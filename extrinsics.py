"""
Eye-in-hand extrinsics data collection for a UR5/UR5e + GoPro (via Elgato capture card).

Move the robot to a pose where the calibration target is visible (freedrive on the
pendant is easiest), then capture. Each capture writes one full-resolution image plus
the corresponding robot pose, which is what cv2.calibrateHandEye() consumes.

Recording control:
Press ENTER to capture the current image + robot pose.
Type "x" then ENTER to finish.

Notes:
- Read-only: this uses RTDEReceiveInterface, never RTDEControlInterface, so it does
  NOT require the pendant to be in Remote Control mode. Leave it in Local Control.
- TCP poses come back with whatever tool offset is configured in the robot's
  installation. If you calibrate against the flange, zero the TCP offset first or
  compensate downstream.
"""

# %%
import os
import sys

# umi/diffusion_policy are not installed into the `umi` conda env, so put a checkout
# on the path. Override with UMI_ROOT=... to use a different one.
UMI_ROOT = os.environ.get('UMI_ROOT', '/home/amiga-bak/johnkim/roboharvest')
sys.path.append(UMI_ROOT)

# NOTE: numpy MUST be imported before anything that pulls in cv2.
# diffusion_policy.common.cv2_util does `import cv2` before `import numpy`, and if cv2
# initializes its thread pool first, the forked UvcCamera child deadlocks before it ever
# sets ready_event -> camera.start_wait() hangs forever with no error. Do not reorder.
import numpy as np

import json
import math
import pathlib
import time
from multiprocessing.managers import SharedMemoryManager

import click
import cv2
import scipy.spatial.transform as st
from rtde_receive import RTDEReceiveInterface

from diffusion_policy.common.cv2_util import (
    get_image_transform, optimal_row_cols)
from umi.common.usb_util import reset_all_elgato_devices, get_sorted_v4l_paths
from umi.real_world.multi_camera_visualizer import MultiCameraVisualizer
from umi.real_world.multi_uvc_camera import MultiUvcCamera
from umi.real_world.video_recorder import VideoRecorder


def format_int(ind):
    return "{:0>6d}".format(ind)


# %%
@click.command()
@click.option('-o', '--output_dir', required=True, help='Directory to write images and poses into')
@click.option('--robot_ip', default='192.168.0.11', help='UR controller IP')
@click.option('--robot_type', default='ur5e', type=click.Choice(['ur5', 'ur5e']))
@click.option('--camera_obs_latency', type=float, default=0.125)
@click.option('--vis/--no-vis', default=True, help='Show the live camera window')
def main(output_dir, robot_ip, robot_type, camera_obs_latency, vis):
    # matches umi.real_world.bimanual_umi_env: ur5e servos at 100Hz, ur5 at 125Hz
    robot_frequency = 100 if robot_type == 'ur5e' else 125

    output_dir = pathlib.Path(output_dir).expanduser().absolute()
    image_dir = output_dir.joinpath('images')
    image_dir.mkdir(parents=True, exist_ok=True)
    joints_path = output_dir.joinpath('joints.txt')
    poses_path = output_dir.joinpath('poses.json')

    # Requires r/w on the Elgato's /dev/bus/usb node (robot_launch.sh does this with
    # `sudo chmod -R 777 /dev/bus/usb`). Resetting works around a capture card firmware bug.
    try:
        reset_all_elgato_devices()
    except PermissionError as e:
        print('[warn] could not reset elgato device:', e)
    time.sleep(0.5)

    v4l_paths = get_sorted_v4l_paths()
    print(f'Found {len(v4l_paths)} camera(s): {v4l_paths}')

    fps = 60
    res = (1920, 1080)
    capture_fps = [fps]
    resolution = [res]
    cap_buffer_size = [1]
    max_obs_buffer_size = 60

    # visualizer runs at a reduced resolution; capture stays full res
    rw, rh, col, row = optimal_row_cols(
        n_cameras=len(v4l_paths),
        in_wh_ratio=4/3,
        max_resolution=(960, 960)
    )

    def vis_tf(data, input_res=res):
        img = data['color']
        f = get_image_transform(
            input_res=input_res,
            output_res=(rw, rh),
            bgr_to_rgb=False
        )
        data['color'] = f(img)
        return data

    vis_transform = [vis_tf]

    video_recorder = [
        VideoRecorder.create_hevc_nvenc(
            fps=f,
            input_pix_fmt='bgr24',
            bit_rate=3000*1000
        ) for f in capture_fps]

    with SharedMemoryManager() as shm_manager:
        camera = MultiUvcCamera(
            dev_video_paths=v4l_paths,
            shm_manager=shm_manager,
            resolution=resolution,
            capture_fps=capture_fps,
            put_downsample=False,
            get_max_k=max_obs_buffer_size,
            receive_latency=camera_obs_latency,
            cap_buffer_size=cap_buffer_size,
            # transform=None so camera.get() yields full 1920x1080 frames for calibration
            transform=None,
            vis_transform=vis_transform,
            video_recorder=video_recorder,
            verbose=False
        )

        multi_cam_vis = None
        if vis:
            multi_cam_vis = MultiCameraVisualizer(
                camera=camera,
                row=row,
                col=col,
                rgb_to_bgr=False
            )

        camera.start(wait=False)
        if multi_cam_vis is not None:
            multi_cam_vis.start(wait=False)
        camera.start_wait()
        if multi_cam_vis is not None:
            multi_cam_vis.start_wait()

        # v4l silently falls back to a supported mode when asked for one it does not
        # have (e.g. 1920x1440 comes back as 1920x1080), which would otherwise only
        # show up as a resolution mismatch much later, in the calibration json.
        probe = camera.get(k=1)[0]['color'][-1]
        got = (probe.shape[1], probe.shape[0])
        assert got == res, (
            f'Requested {res[0]}x{res[1]} but the camera delivered {got[0]}x{got[1]}. '
            'That mode is not supported by the capture card.')
        print(f'Camera confirmed at {got[0]}x{got[1]}')

        print(f'Connecting to {robot_type} at {robot_ip} ...')
        rtde_r = RTDEReceiveInterface(hostname=robot_ip, frequency=robot_frequency)
        assert rtde_r.isConnected(), f'Could not connect to robot at {robot_ip}'
        print(f'Connected. robot_mode={rtde_r.getRobotMode()} '
              f'safety_mode={rtde_r.getSafetyMode()}')

        # wait for camera data and robot state
        time.sleep(1.0)

        records = list()
        last_camera_data = None
        ind = 0
        with open(joints_path, 'w') as f:
            pass

        try:
            while True:
                command = input(f'[{ind}] ENTER to capture, "x" to finish: ')
                if command.strip() == 'x':
                    break

                # robot state first, so it is as close as possible to the frame we keep
                actual_q = rtde_r.getActualQ()
                actual_tcp = rtde_r.getActualTCPPose()

                # UR returns the TCP as position + rotation vector (axis-angle)
                pos = np.array(actual_tcp[:3])
                rotvec = np.array(actual_tcp[3:])
                tx_base_tcp = np.eye(4)
                tx_base_tcp[:3, :3] = st.Rotation.from_rotvec(rotvec).as_matrix()
                tx_base_tcp[:3, 3] = pos

                k = math.ceil(2 * 1 * (60 / 10)) + 2
                last_camera_data = camera.get(k=k, out=last_camera_data)
                camera_data = last_camera_data[0]
                ee_im = camera_data['color'][-1]

                im_name = f'{format_int(ind)}.JPG'
                cv2.imwrite(str(image_dir.joinpath(im_name)), ee_im)

                # joints.txt kept in degrees for backwards compatibility
                joints_deg = np.rad2deg(actual_q)
                with open(joints_path, 'a') as f:
                    f.write('[' + ', '.join(str(j) for j in joints_deg) + ']\n')

                records.append({
                    'index': ind,
                    'image': im_name,
                    'joints_rad': list(actual_q),
                    'joints_deg': joints_deg.tolist(),
                    'tcp_pose': list(actual_tcp),
                    'tx_base_tcp': tx_base_tcp.tolist(),
                    'robot_timestamp': rtde_r.getTimestamp(),
                    'camera_timestamp': float(camera_data['timestamp'][-1]),
                })
                with open(poses_path, 'w') as f:
                    json.dump(records, f, indent=2)

                print(f'  saved {im_name}  {ee_im.shape[1]}x{ee_im.shape[0]}')
                print(f'  joints (deg): {np.round(joints_deg, 2)}')
                print(f'  tcp xyz (m) : {np.round(pos, 4)}')
                ind += 1
        finally:
            rtde_r.disconnect()

            if multi_cam_vis is not None:
                multi_cam_vis.stop(wait=False)
            camera.stop(wait=False)
            camera.stop_wait()
            if multi_cam_vis is not None:
                multi_cam_vis.stop_wait()

        print(f'Captured {ind} pose(s) to {output_dir}')


# %%
if __name__ == "__main__":
    main()
