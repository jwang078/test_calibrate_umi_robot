"""
Usage:
(umi): python scripts_real/eval_real_umi.py -i data/outputs/2023.10.26/02.25.30_train_diffusion_unet_timm_umi/checkpoints/latest.ckpt -o data_local/cup_test_data

================ Human in control ==============
Robot movement:
Move your SpaceMouse to move the robot EEF (locked in xy plane).
Press SpaceMouse right button to unlock z axis.
Press SpaceMouse left button to enable rotation axes.

Recording control:
Click the opencv window (make sure it's in focus).
Press "C" to start evaluation (hand control over to policy).
Press "Q" to exit program.

================ Policy in control ==============
Make sure you can hit the robot hardware emergency-stop button quickly! 

Recording control:
Press "S" to stop evaluation and gain control back.
"""

# %%
import os
import sys
import types
import glob
import importlib
import math
import pathlib
import time
from multiprocessing.managers import SharedMemoryManager

# Import umi/diffusion_policy from the upstream checkout without modifying anything in
# it - every change for this policy lives in this file. Override with UMI_ROOT=...
# Harry's training repo: the checkpoint was trained against this tree, so its
# cv2_util (get_image_transform(is_mask=...)) and timm_obs_encoder are the ones the
# policy's preprocessing expects. Override with UMI_ROOT=... to run against another.
UMI_ROOT = os.environ.get(
    'UMI_ROOT', '/home/amiga-bak/jennyw2/universal_manipulation_interface')
if UMI_ROOT not in sys.path:
    sys.path.insert(0, UMI_ROOT)

# this folder, so gripper_driver.py and local_gripper_controller.py resolve no matter
# what the working directory is (main() chdir's into UMI_ROOT)
HERE = os.path.dirname(os.path.abspath(__file__))
if HERE not in sys.path:
    sys.path.insert(0, HERE)
DEFAULT_MASK_DIR = os.path.join(HERE, 'config', 'masks')

# NOTE: numpy MUST be imported before cv2. If cv2 initializes its thread pool first,
# the forked UvcCamera child can deadlock before it ever sets ready_event, and
# camera.start_wait() then hangs forever with a black visualizer window and no
# "Waiting for camera" line. Same bug previously fixed in intrinsics.py/extrinsics.py;
# the headless camera repro only worked because it imported numpy first. Do not reorder.
import numpy as np

import av
import click
import cv2
import yaml
import dill
import hydra
import scipy.spatial.transform as st
import torch
from omegaconf import OmegaConf
import json
from diffusion_policy.common.replay_buffer import ReplayBuffer
from diffusion_policy.common.cv2_util import (
    get_image_transform
)
from umi.common.cv_util import (
    parse_fisheye_intrinsics,
    FisheyeRectConverter,
)
from diffusion_policy.common.pytorch_util import dict_apply
from diffusion_policy.workspace.base_workspace import BaseWorkspace
from umi.common.precise_sleep import precise_wait

# ---------------------------------------------------------------------------------
# Use the UMI gripper, not the pruner.
#
# umi/real_world/gripper_controller.py:11 imports GripperDriver from pruner_driver, so
# BimanualUmiEnv drives this gripper as a pair of shears. local_gripper_controller.py
# is that file copied into this folder with only that import changed.
#
# bimanual_umi_env does `from umi.real_world.gripper_controller import GripperController`
# at import time, so the swap has to happen on the module object BEFORE that import
# below -- rebinding afterwards would leave bimanual_umi_env holding the upstream class.
# ---------------------------------------------------------------------------------
import debug_video
from local_gripper_controller import GripperController as _LocalGripperController


class _UmiGripperController(_LocalGripperController):
    """The UMI gripper (gripper_driver.py, Dynamixel over /dev/ttyUSB0), in millimetres.

    Harry's rig used a WSG, so his bimanual_umi_env builds the gripper with
    use_meters=True and the controller scales m<->mm around it. This is the UMI gripper
    instead, whose driver speaks millimetres, and every width in this file -- bounds,
    binary endpoints, task configs -- is in millimetres to match. Forcing
    use_meters=False keeps the controller out of the way rather than converting twice.
    """

    def __init__(self, *args, use_meters=True, **kwargs):
        super().__init__(*args, use_meters=False, **kwargs)


# Harry's repo calls it wsg_controller.WSGController; John's checkout calls it
# gripper_controller.GripperController and points at the pruner driver. Replace
# whichever this UMI_ROOT provides, so either tree gets the UMI gripper.
_patched_gripper = []
for _mod_name, _attr in (('umi.real_world.wsg_controller', 'WSGController'),
                         ('umi.real_world.gripper_controller', 'GripperController')):
    try:
        _mod = importlib.import_module(_mod_name)
    except ImportError:
        continue
    setattr(_mod, _attr, _UmiGripperController)
    _patched_gripper.append(f'{_mod_name}.{_attr}')
assert _patched_gripper, (
    'no gripper controller module found under UMI_ROOT; expected '
    'umi.real_world.wsg_controller or umi.real_world.gripper_controller')


# His bimanual_umi_env imports FrankaInterpolationController at module scope, which
# needs zerorpc. That is not installed and not needed here -- this rig is a UR5 driven
# through RTDEInterpolationController. Register a stub so the import resolves without
# adding a dependency; constructing it would raise rather than silently misbehave.
try:
    importlib.import_module('umi.real_world.franka_interpolation_controller')
except ImportError:
    _franka_stub = types.ModuleType('umi.real_world.franka_interpolation_controller')

    class _FrankaUnavailable:
        def __init__(self, *args, **kwargs):
            raise RuntimeError(
                'FrankaInterpolationController is stubbed out: zerorpc is not '
                'installed. This configuration drives a UR5, so nothing should be '
                'constructing it.')

    _franka_stub.FrankaInterpolationController = _FrankaUnavailable
    sys.modules['umi.real_world.franka_interpolation_controller'] = _franka_stub

from umi.real_world.bimanual_umi_env import BimanualUmiEnv
from umi.real_world.keystroke_counter import (
    KeystrokeCounter, Key, KeyCode
)
from umi.real_world.real_inference_util import (get_real_obs_dict,
                                                get_real_obs_resolution,
                                                get_real_umi_obs_dict,
                                                get_real_umi_action)
from umi.real_world.spacemouse_shared_memory import Spacemouse
from umi.common.pose_util import pose_to_mat, mat_to_pose

OmegaConf.register_new_resolver("eval", eval, replace=True)

#DEFAULT_HOME_POSE = np.array([[0.12357797, -0.42613301,  0.12051668,  0.07648574, -2.91123652,  0.97365308]])
#DEFAULT_PLACE_POSE1 = np.array([[-0.39994505, -0.19403139,  0.13250884, -1.61301315, -2.01612091,  0.62840259]])
#DEFAULT_PLACE_POSE2 = np.array([[-0.39994505, -0.19403139,  0.13250884, -1.61301315, -2.01612091,  0.62840259]])
DEFAULT_HOME_POSE = np.array([[0.07694867, -0.51140469,  0.15070903,  2.37816143, -0.09368005,  0.08724988]])
DEFAULT_PLACE_POSE1 = np.array([[0.02468867227437443, -0.5112246870994449, 0.152429029345515, 2.3781614303589023, -0.09368004649880722, 0.08724988251926041]])
DEFAULT_PLACE_POSE2 = np.array([[0.024688686710721216, -0.5158646137714775, 0.18353437288599483, 2.37816143023151, -0.09368004687151163, 0.08724988279573753]])

# The training meshes were baked at +90 degrees about Z:
#     p_pipeline = PIPELINE_FROM_UMI @ p_umi
# Pose estimation therefore stored T_training = T_robot @ inv(PIPELINE_FROM_UMI).
# Keep the robot environment in its native TCP frame and convert only at the policy
# boundary so teleoperation, collision handling, and recorded robot poses are unchanged.
# UMI_FRAME_FIX=0 disables the conversion entirely, for A/B-ing raw behavior or for
# using the experimental UMI_TOOL_ROT_DEG knob below. Default 1 = Harry's fix active.
UMI_FRAME_FIX = os.environ.get('UMI_FRAME_FIX', '1') != '0'

# Experimental alternative (restored from 1309da7), usable ONLY with UMI_FRAME_FIX=0:
#   UMI_TOOL_ROT_DEG=<deg>       rotation about tool z
#   UMI_TOOL_ROT_MODE=full       conjugate obs AND actions (equivalent to Harry's fix
#                                when deg=-90 -- prefer UMI_FRAME_FIX=1 for that)
#   UMI_TOOL_ROT_MODE=action     obs stay raw; only the decoded action's relative
#                                motion is re-mapped (executed = base @ D @ rel @ D^-1)
UMI_TOOL_ROT_DEG = float(os.environ.get('UMI_TOOL_ROT_DEG', '0'))
UMI_TOOL_ROT_MODE = os.environ.get('UMI_TOOL_ROT_MODE', 'full')
assert UMI_TOOL_ROT_MODE in ('full', 'action'), UMI_TOOL_ROT_MODE
if UMI_FRAME_FIX and UMI_TOOL_ROT_DEG != 0:
    raise SystemExit(
        'Both UMI_FRAME_FIX (default on) and UMI_TOOL_ROT_DEG are active -- they '
        'would double-apply. Run with UMI_FRAME_FIX=0 to use UMI_TOOL_ROT_DEG, or '
        'unset UMI_TOOL_ROT_DEG.')

PIPELINE_FROM_UMI = np.array([
    [0.0, -1.0, 0.0, 0.0],
    [1.0,  0.0, 0.0, 0.0],
    [0.0,  0.0, 1.0, 0.0],
    [0.0,  0.0, 0.0, 1.0],
], dtype=np.float64)
UMI_FROM_PIPELINE = np.linalg.inv(PIPELINE_FROM_UMI)

_TOOL_ROT_MAT = np.eye(4)
_TOOL_ROT_MAT[:3, :3] = st.Rotation.from_euler(
    'z', UMI_TOOL_ROT_DEG, degrees=True).as_matrix()
_TOOL_ROT_INV = np.linalg.inv(_TOOL_ROT_MAT)


def robot_obs_to_training_frame(env_obs, n_robots):
    """Return a shallow copy whose TCP poses use the baked training-mesh frame."""
    result = dict(env_obs)
    if UMI_FRAME_FIX:
        right = UMI_FROM_PIPELINE
    elif UMI_TOOL_ROT_DEG != 0 and UMI_TOOL_ROT_MODE == 'full':
        right = _TOOL_ROT_MAT
    else:                       # disabled, or action-mode (obs stay raw)
        return result
    for robot_idx in range(n_robots):
        pos_key = f'robot{robot_idx}_eef_pos'
        rot_key = f'robot{robot_idx}_eef_rot_axis_angle'
        robot_pose = np.concatenate([
            env_obs[pos_key], env_obs[rot_key]
        ], axis=-1)
        training_pose = mat_to_pose(pose_to_mat(robot_pose) @ right)
        result[pos_key] = training_pose[..., :3]
        result[rot_key] = training_pose[..., 3:]
    return result


def training_actions_to_robot_frame(actions, n_robots, env_obs=None):
    """Convert decoded absolute policy targets back to native UR TCP poses.

    UMI_FRAME_FIX / full-mode knob: right-multiply by the inverse frame matrix.
    action-mode knob: obs were raw, so re-map the relative motion instead:
    executed = base @ D @ rel @ D^-1 with rel = base^-1 @ decoded, base from the same
    obs the decode used.
    """
    result = np.asarray(actions).copy()
    if UMI_FRAME_FIX:
        right = PIPELINE_FROM_UMI
    elif UMI_TOOL_ROT_DEG != 0 and UMI_TOOL_ROT_MODE == 'full':
        right = _TOOL_ROT_INV
    elif UMI_TOOL_ROT_DEG != 0 and UMI_TOOL_ROT_MODE == 'action':
        assert env_obs is not None, 'action-mode conversion needs env_obs'
        for robot_idx in range(n_robots):
            base = pose_to_mat(np.concatenate([
                np.asarray(env_obs[f'robot{robot_idx}_eef_pos'])[-1],
                np.asarray(env_obs[f'robot{robot_idx}_eef_rot_axis_angle'])[-1]],
                axis=-1))
            base_inv = np.linalg.inv(base)
            pose_slice = slice(7 * robot_idx, 7 * robot_idx + 6)
            for t in range(result.shape[0]):
                rel = base_inv @ pose_to_mat(result[t, pose_slice])
                result[t, pose_slice] = mat_to_pose(
                    base @ _TOOL_ROT_MAT @ rel @ _TOOL_ROT_INV)
        return result
    else:
        return result
    for robot_idx in range(n_robots):
        pose_slice = slice(7 * robot_idx, 7 * robot_idx + 6)
        training_pose_mat = pose_to_mat(result[..., pose_slice])
        result[..., pose_slice] = mat_to_pose(training_pose_mat @ right)
    return result


def validate_rollout_frame_conversion():
    """Fail before hardware startup if the policy-frame shim is not self-consistent."""
    robot_pose = np.array([[0.12, -0.34, 0.56, 0.21, -0.32, 0.13]])
    env_obs = {
        'robot0_eef_pos': robot_pose[:, :3],
        'robot0_eef_rot_axis_angle': robot_pose[:, 3:],
    }
    training_obs = robot_obs_to_training_frame(env_obs, n_robots=1)
    training_pose = np.concatenate([
        training_obs['robot0_eef_pos'],
        training_obs['robot0_eef_rot_axis_angle'],
    ], axis=-1)
    training_action = np.concatenate([
        training_pose, np.zeros((len(training_pose), 1))
    ], axis=-1)
    round_trip = training_actions_to_robot_frame(training_action, n_robots=1)
    assert np.allclose(
        pose_to_mat(round_trip[:, :6]), pose_to_mat(robot_pose), atol=1e-9), (
        'UMI rollout frame conversion failed its pose round-trip check')

    # A camera-left/native -X move is encoded as -Y by the baked training frame.
    # Reconstructing in the training frame and converting the absolute target back
    # must recover -X, rather than sending the encoded -Y directly to the robot.
    robot_current = np.eye(4)
    robot_left_target = np.eye(4)
    robot_left_target[0, 3] = -0.1
    training_current = robot_current @ UMI_FROM_PIPELINE
    training_left_target = robot_left_target @ UMI_FROM_PIPELINE
    training_delta = np.linalg.inv(training_current) @ training_left_target
    assert np.allclose(training_delta[:3, 3], [0.0, -0.1, 0.0], atol=1e-9)
    corrected_target = training_current @ training_delta @ PIPELINE_FROM_UMI
    assert np.allclose(corrected_target, robot_left_target, atol=1e-9), (
        'UMI rollout frame conversion failed its camera-left direction check')

# ---------------------------------------------------------------------------------
# gripper_width <-> gripper_closed
#
# chili_place_plate.ckpt was trained with an obs key `robot0_gripper_closed`, while
# BimanualUmiEnv reports `robot0_gripper_width`. "closed" means the jaws are near
# touching and "open" means near maximum travel, so the two are the same quantity
# normalized and flipped.
#
# UNITS: bimanual_umi_env.py:255 builds the controller with use_meters=False, so
# gripper_controller.py sets scale = 1.0 and its `* self.scale` / `/ self.scale` lines
# are no-ops -- the "meters to mm" comments there describe a path that is not taken.
# The value therefore arrives in whatever unit the driver uses. With the UMI driver
# (see local_gripper_controller.py) that is get_state()['position'] in MILLIMETRES,
# 0 = closed and 80 = fully open, the same convention test_gripper.py uses.
#
# Treated as continuous rather than a hard 0/1 threshold: if the policy really did
# learn a binary signal its outputs sit near 0 and 1 anyway and map to fully open /
# fully closed, whereas thresholding a continuous signal would throw away the
# intermediate widths. Set UMI_GRIPPER_BINARY=1 to threshold instead.
# ---------------------------------------------------------------------------------
UMI_GRIPPER_MAX_WIDTH_MM = 80.0   # matches OPEN_MM in test_gripper.py
# None -> detected from the checkpoint's normalizer stats (detect_gripper_binary).
# UMI_GRIPPER_BINARY=0/1 forces it.
_env_binary = os.environ.get('UMI_GRIPPER_BINARY')
UMI_GRIPPER_BINARY = None if _env_binary is None else (_env_binary == '1')

# Thresholds for the two directions. They are NOT the same quantity:
#  - OBS: turning a measured width into the flag. 0.5 is the geometric midpoint of the
#    jaw range and is what "half open" means physically.
#  - ACTION: turning the policy's output into open/close. A partially trained model can
#    sit well below 0.5 even when it means to close, so this is worth tuning; Harry ran
#    ~0.15-0.2 rather than 0.5.
UMI_GRIPPER_OBS_THRESHOLD = float(os.environ.get('UMI_GRIPPER_OBS_THRESHOLD', '0.5'))
UMI_GRIPPER_ACTION_THRESHOLD = float(
    os.environ.get('UMI_GRIPPER_ACTION_THRESHOLD', '0.5'))

# gripper_driver.py:73 subtracts this from every commanded width, so commanded W puts
# the jaws at W - offset. Used only to report jaw widths alongside commands.
UMI_GRIPPER_OFFSET_MM = 5.0

# Task-specific binary endpoints in COMMANDED mm. A binary policy only asks for
# open/closed, so what those mean physically depends on the object, not the policy:
# closing to 3 mm on a 75 mm can just stalls the motor. None -> use the bounds.
UMI_GRIPPER_OPEN_MM = None
UMI_GRIPPER_CLOSE_MM = None


def get_inference_augmentation(cli_value):
    if cli_value is not None:
        return cli_value
    value = os.environ.get('INFERENCE_AUGMENTATION', '1')
    if value not in {'0', '1'}:
        raise ValueError('INFERENCE_AUGMENTATION must be 0 or 1')
    return value == '1'

# Bounds on what we COMMAND, to keep the jaws off both mechanical stops.
#
# gripper_driver.set_gripper_width subtracts self.offset (5 mm) before converting to
# ticks, so commanding W puts the jaws at W-5 mm.
#
# Closed end: commanding 0 targets 0 mm and drives into the stop. A test_gripper.py run
# measured the jaws settling at 1.3 mm having never reached target, with peak load 46.5%
# against 7-35% for free moves -- i.e. it stalls against the mechanism and holds there.
# Commanding 8 mm puts the jaws near 3 mm, closed but off the stop.
#
# Open end: the calibrated open position is derived from wheel geometry, not measured
# against a physical limit, so the true open extreme is unknown. The same run showed
# 35.5% peak load returning to open versus 7.2% on the first move, which suggests some
# binding out there. 78 mm backs off ~2 mm from the widest we have evidence for.
#
# Both are commanded-width limits in mm and only affect the ACTION path; observations
# still report the true measured width. Widen or disable via the env vars.
# Teleop gripper speed, MILLIMETRES per second. Upstream's 0.5 was metres/s, which
# crossed the 0.08 m range in ~0.16 s. With gripper_target_pos in the driver's
# millimetres that same 0.5 becomes 0.05 mm per 10 Hz cycle -- 140 s to cross the 70 mm
# range, which reads as the spacemouse buttons doing nothing at all. 40 mm/s crosses it
# in about 1.8 s.
UMI_GRIPPER_SPEED_MM_S = float(os.environ.get('UMI_GRIPPER_SPEED_MM_S', '40.0'))
UMI_GRIPPER_CMD_MIN_MM = float(os.environ.get('UMI_GRIPPER_CMD_MIN_MM', '8.0'))
UMI_GRIPPER_CMD_MAX_MM = float(os.environ.get('UMI_GRIPPER_CMD_MAX_MM', '78.0'))
assert 0.0 <= UMI_GRIPPER_CMD_MIN_MM < UMI_GRIPPER_CMD_MAX_MM <= UMI_GRIPPER_MAX_WIDTH_MM, (
    f'bad gripper command bounds: [{UMI_GRIPPER_CMD_MIN_MM}, {UMI_GRIPPER_CMD_MAX_MM}] '
    f'must lie within [0, {UMI_GRIPPER_MAX_WIDTH_MM}]')


def gripper_width_to_closed(width_mm):
    """Env width in mm (0 shut, 80 open) -> the policy's `closed` scalar (0..1)."""
    closed = 1.0 - np.asarray(width_mm, dtype=np.float64) / UMI_GRIPPER_MAX_WIDTH_MM
    closed = np.clip(closed, 0.0, 1.0)
    if UMI_GRIPPER_BINARY:
        closed = (closed > UMI_GRIPPER_OBS_THRESHOLD).astype(np.float64)
    return closed


def gripper_closed_to_width(closed):
    """The policy's `closed` scalar -> a width command in mm for gripper_driver.

    Bounded to [UMI_GRIPPER_CMD_MIN_MM, UMI_GRIPPER_CMD_MAX_MM] so a policy asking for
    fully shut or fully open does not park the jaws against a mechanical stop and hold
    there. Only the command is bounded; observations remain the true measured width.
    """
    closed = np.clip(np.asarray(closed, dtype=np.float64), 0.0, 1.0)
    if UMI_GRIPPER_BINARY:
        closed = (closed > UMI_GRIPPER_ACTION_THRESHOLD).astype(np.float64)
        if UMI_GRIPPER_OPEN_MM is not None or UMI_GRIPPER_CLOSE_MM is not None:
            open_mm = (UMI_GRIPPER_OPEN_MM if UMI_GRIPPER_OPEN_MM is not None
                       else UMI_GRIPPER_CMD_MAX_MM)
            close_mm = (UMI_GRIPPER_CLOSE_MM if UMI_GRIPPER_CLOSE_MM is not None
                        else UMI_GRIPPER_CMD_MIN_MM)
            width = np.where(closed > 0.5, close_mm, open_mm)
            return np.clip(width, UMI_GRIPPER_CMD_MIN_MM, UMI_GRIPPER_CMD_MAX_MM)
    width = (1.0 - closed) * UMI_GRIPPER_MAX_WIDTH_MM
    return np.clip(width, UMI_GRIPPER_CMD_MIN_MM, UMI_GRIPPER_CMD_MAX_MM)


def add_gripper_closed_obs(env_obs, n_robots):
    """Add robot{i}_gripper_closed alongside the env's robot{i}_gripper_width.

    Additive on purpose: the width keys stay untouched so recording, logging and the
    teleop path downstream keep seeing exactly what they expect.
    """
    for i in range(n_robots):
        width = env_obs.get(f'robot{i}_gripper_width')
        if width is not None:
            env_obs[f'robot{i}_gripper_closed'] = gripper_width_to_closed(width)
    return env_obs


def convert_action_gripper(action, n_robots):
    """get_real_umi_action returns 7 values per robot: [x,y,z,rx,ry,rz,grip].

    The policy's 10-vector carries `closed` in its last slot and that passes straight
    through, so element 6 arrives as `closed` where the env wants meters.
    """
    action = np.asarray(action).copy()
    for i in range(n_robots):
        action[..., 7 * i + 6] = gripper_closed_to_width(action[..., 7 * i + 6])
    return action


def preflight_check_tcp(robots_config, tol_pos=0.002, tol_rot=0.01):
    """Abort unless the robot's active TCP already matches the configured tcp_offset.

    rtde_interpolation_controller.py:238 calls rtde_c.setTcp(...) on the control
    connection, then immediately reads rtde_r.getActualTCPPose() on a *separate*
    receive connection with no delay and no verification. If the robot's active TCP
    differs from the configured one, that read can come back expressed in the old
    frame, and the controller's very first servoL then drives the arm until the new
    TCP reaches those old coordinates -- a motion equal to the difference between the
    two definitions, at vel=0.5/acc=0.5, before any collision guard is in play.

    On 2026-08-09 the pendant held 0,0,0 while the config asked for 0.235, and the arm
    lunged 23.5 cm into a self-collision at startup, damaging the end effector.

    This is read-only: getTCPOffset() then disconnect. Nothing is commanded. It runs
    before any hardware is brought up, so a mismatch stops the program rather than the
    robot. There is deliberately no flag to skip it.
    """
    from rtde_control import RTDEControlInterface

    for i, rc in enumerate(robots_config):
        ip = rc['robot_ip']
        expected = np.array([0., 0., float(rc['tcp_offset']), 0., 0., 0.])
        # same rate bimanual_umi_env uses, so we talk to the robot the way it will
        freq = 100 if rc['robot_type'] == 'ur5e' else 125

        try:
            rtde_c = RTDEControlInterface(hostname=ip, frequency=freq)
        except Exception as e:
            raise SystemExit(
                f'[preflight] robot{i} at {ip}: could not connect to verify the TCP '
                f'({e}).\nRefusing to start: an unverified TCP is what caused the '
                'startup lunge. Check the robot is powered, reachable, and in Remote '
                'Control mode.')
        try:
            actual = np.array(rtde_c.getTCPOffset(), dtype=float)
        finally:
            try:
                rtde_c.stopScript()
            except Exception:
                pass
            try:
                rtde_c.disconnect()
            except Exception:
                pass

        d_pos = float(np.abs(actual[:3] - expected[:3]).max())
        d_rot = float(np.abs(actual[3:] - expected[3:]).max())
        if d_pos > tol_pos or d_rot > tol_rot:
            raise SystemExit(
                f'[preflight] robot{i} at {ip}: TCP MISMATCH -- refusing to start.\n'
                f'  robot active TCP : {np.round(actual, 4).tolist()}\n'
                f'  config tcp_offset: {np.round(expected, 4).tolist()}\n'
                f'  difference       : {d_pos * 1000:.1f} mm, {d_rot:.4f} rad\n\n'
                f'Starting like this would servo the arm about {d_pos * 1000:.0f} mm '
                'on the first control cycle.\n'
                'Fix by making the two agree: set the TCP on the pendant under\n'
                '  Installation -> General -> TCP   (millimetres; Z is along the tool)\n'
                'to match tcp_offset in the robot config, or edit the config to match '
                'the pendant.\n'
                'The pendant needs Local Control + Manual mode to edit Installation.')

        print(f'[preflight] robot{i} TCP verified: z={actual[2]:.4f} m '
              f'(config {expected[2]:.4f}, diff {d_pos * 1000:.2f} mm)')


def load_task_config(path):
    """Read a tasks/*.yaml and return its gripper settings.

    Per-task hyperparameters live in files rather than in the launch command so the
    number that made a given object hold is recorded next to what it was measured on.
    Explicit CLI flags still win, so a file is a default, not a lock.
    """
    with open(os.path.expanduser(path), 'r') as f:
        cfg = yaml.safe_load(f)
    g = cfg.get('gripper') or {}
    print(f"[task] {cfg.get('name', path)}: {cfg.get('description', '')}")
    return cfg, g


def apply_task_gripper_settings(g):
    """Push a task file's gripper bounds/thresholds onto the module globals."""
    global UMI_GRIPPER_CMD_MIN_MM, UMI_GRIPPER_CMD_MAX_MM
    global UMI_GRIPPER_OBS_THRESHOLD, UMI_GRIPPER_ACTION_THRESHOLD
    for key, name in (('cmd_min_mm', 'UMI_GRIPPER_CMD_MIN_MM'),
                      ('cmd_max_mm', 'UMI_GRIPPER_CMD_MAX_MM'),
                      ('obs_threshold', 'UMI_GRIPPER_OBS_THRESHOLD'),
                      ('action_threshold', 'UMI_GRIPPER_ACTION_THRESHOLD')):
        if g.get(key) is None:
            continue
        # an explicit env var is a deliberate override for this run, so it wins
        env_name = name if name.startswith('UMI_') else name
        if os.environ.get(env_name) is not None:
            print(f'[task]   {key}: kept {env_name} from the environment')
            continue
        globals()[name] = float(g[key])
        print(f'[task]   {key} -> {name} = {float(g[key])}')
    assert 0.0 <= UMI_GRIPPER_CMD_MIN_MM < UMI_GRIPPER_CMD_MAX_MM <= UMI_GRIPPER_MAX_WIDTH_MM, (
        f'task file gives bad bounds [{UMI_GRIPPER_CMD_MIN_MM}, '
        f'{UMI_GRIPPER_CMD_MAX_MM}], must lie within [0, {UMI_GRIPPER_MAX_WIDTH_MM}]')


def preflight_check_camera(black_threshold=12):
    """Refuse to start if the camera is contended or is producing black frames.

    Two failures have produced a black feed here, and both are invisible until the run
    is already up:

    1. A previous run still alive and holding the capture card. The next run then calls
       reset_all_elgato_devices() underneath it, the card re-enumerates (the old node
       shows up as "(deleted)" in /proc/PID/fd), and the new run gets a valid handle
       onto a card left mid-reset.
    2. No signal reaching the card at all -- GoPro asleep, off, or HDMI unplugged.

    Checked here, before the reset and before any hardware is brought up, so the fix is
    a printed command rather than a black window.
    """
    # --- 1. anything else holding a video device, live or deleted node
    me = os.getpid()
    holders = {}
    for entry in glob.glob('/proc/[0-9]*/fd/*'):
        try:
            target = os.readlink(entry)
        except OSError:
            continue
        if '/dev/video' not in target:
            continue
        pid = int(entry.split('/')[2])
        if pid == me:
            continue
        holders.setdefault(pid, set()).add(target)

    if holders:
        lines = []
        for pid, targets in sorted(holders.items()):
            try:
                cmd = open(f'/proc/{pid}/cmdline').read().replace('\0', ' ').strip()
            except OSError:
                cmd = '<gone>'
            stale = any('deleted' in t for t in targets)
            lines.append(f'    pid {pid}{"  [STALE handle]" if stale else ""}: '
                         f'{cmd[:90]}')
            for t in sorted(targets):
                lines.append(f'        {t}')
        raise SystemExit(
            '[preflight] another process is holding the capture card:\n'
            + '\n'.join(lines)
            + '\n\nStarting now would reset the card underneath it and give this run a '
              'black feed.\nFix:\n'
              '    pkill -f "[e]val_real_local"\n'
              'then rerun. (The [e] stops pkill matching its own command line.)')

    # --- 2. is anything actually arriving
    paths = sorted(glob.glob('/dev/v4l/by-id/*index0'))
    if not paths:
        raise SystemExit(
            '[preflight] no Elgato capture device under /dev/v4l/by-id/.\n'
            'Fix: check the USB cable, then    lsusb | grep -i elgato')
    cap = cv2.VideoCapture(paths[0], cv2.CAP_V4L2)
    try:
        if not cap.isOpened():
            raise SystemExit(f'[preflight] could not open {paths[0]}.\n'
                             'Fix:\n    sudo chmod -R 777 /dev/bus/usb')
        frame = None
        for _ in range(10):        # first frames after open are often blank
            ok, f = cap.read()
            if ok and f is not None:
                frame = f
                if f.max() >= black_threshold:
                    break
    finally:
        cap.release()

    if frame is None:
        raise SystemExit(f'[preflight] {paths[0]} opened but returned no frames.\n'
                         'Fix: power-cycle the GoPro, then rerun.')
    if frame.max() < black_threshold:
        raise SystemExit(
            f'[preflight] camera is producing BLACK frames '
            f'(max pixel {int(frame.max())}, mean {frame.mean():.1f}).\n'
            'No signal is reaching the capture card. Usually the GoPro is asleep, '
            'powered off, or its HDMI is out.\nCheck it is on and outputting, then '
            'confirm with:\n'
            f'    ffmpeg -f v4l2 -video_size 1920x1080 -i {paths[0]} -frames:v 1 -y '
            '/tmp/probe.png')
    print(f'[preflight] camera OK: {paths[0]} '
          f'(mean {frame.mean():.1f}, max {int(frame.max())})')


def detect_gripper_binary(payload):
    """Infer from the checkpoint whether gripper_closed was binary during training.

    The normalizer stores the training input_stats. For a signal taking only 0 and 1
    with P(1)=p, mean is p and std is exactly sqrt(p*(1-p)) -- the largest std any
    variable bounded to [0,1] can have at that mean. A continuous signal with the same
    mean necessarily has a smaller one, so a close match is strong evidence the data was
    two-valued. Both chili_place_plate checkpoints match to four decimals.

    Matters because the policy never saw intermediate values: handing it 0.5 for a
    half-open gripper is off-distribution on a channel it learned to read as a flag.
    """
    sd = payload.get('state_dicts', {}).get('model', {})
    pre = 'normalizer.params_dict.robot0_gripper_closed.input_stats.'
    stats = {k[len(pre):]: v for k, v in sd.items() if k.startswith(pre)}
    if not {'min', 'max', 'mean', 'std'} <= set(stats):
        print('[preflight] gripper: no normalizer stats found, assuming continuous')
        return False

    mn = float(np.asarray(stats['min']).ravel()[0])
    mx = float(np.asarray(stats['max']).ravel()[0])
    mean = float(np.asarray(stats['mean']).ravel()[0])
    std = float(np.asarray(stats['std']).ravel()[0])
    bernoulli_std = math.sqrt(max(mean * (1.0 - mean), 0.0))
    is_binary = (abs(mn) < 1e-3 and abs(mx - 1.0) < 1e-3
                 and abs(std - bernoulli_std) < 5e-3)
    print(f'[preflight] gripper training stats: min={mn:.3f} max={mx:.3f} '
          f'mean={mean:.4f} std={std:.4f} (bernoulli std would be '
          f'{bernoulli_std:.4f}) -> {"BINARY" if is_binary else "continuous"}')
    return is_binary


def preflight_check_policy_cfg(cfg):
    """Catch checkpoint/code mismatches before any hardware is brought up.

    Model construction is deliberately deferred until after the env forks (see the
    CUDA-vs-nvenc comment at the call site), so a checkpoint whose config does not
    match this checkout only blows up once cameras, gripper and robot are already
    running -- which is how the add_gaussian_blur TypeError was hit with the arm live.

    Comparing the target's __init__ signature against the config keys needs neither
    CUDA nor a fork, so it can run first.
    """
    import inspect

    for key in ('policy', 'policy.obs_encoder'):
        node = OmegaConf.select(cfg, key)
        if node is None or '_target_' not in node:
            continue
        try:
            cls = hydra.utils.get_class(node['_target_'])
        except Exception as e:
            raise SystemExit(
                f'[preflight] cannot import {key}._target_ = {node["_target_"]}: {e}')

        sig = inspect.signature(cls.__init__)
        if any(p.kind == p.VAR_KEYWORD for p in sig.parameters.values()):
            continue  # **kwargs swallows anything, nothing to check

        accepted = set(sig.parameters) - {'self'}
        given = {k for k in node.keys() if not k.startswith('_')}
        unknown = sorted(given - accepted)
        if unknown:
            raise SystemExit(
                f'[preflight] {key}._target_ = {node["_target_"]}\n'
                f'  does not accept: {unknown}\n\n'
                'The checkpoint was trained against a different version of this code, '
                'so it cannot be instantiated here.\nRefusing to start before bringing '
                'up the robot and cameras.')

    print('[preflight] policy config matches this checkout')


_warned_extra_obs = set()


def filter_obs_dict(obs_dict_np, shape_meta):
    """Keep only the obs keys this checkpoint was trained on.

    get_real_umi_obs_dict adds robot{i}_eef_rot_axis_angle_wrt_start unconditionally
    whenever episode_start_pose is given (real_inference_util.py:167), without checking
    shape_meta. Upstream checkpoints list that key, so the extra entry is harmless
    there. This one does not, and LinearNormalizer.normalize() then raises
    AttributeError on a key it holds no statistics for.

    Filtering against shape_meta rather than hardcoding the key keeps this correct for
    a checkpoint that does want _wrt_start: episode_start_pose is still passed through,
    so the key survives the filter whenever shape_meta asks for it.
    """
    wanted = set(shape_meta['obs'].keys())
    extra = sorted(set(obs_dict_np) - wanted)
    for k in extra:
        if k not in _warned_extra_obs:   # once per key, not per inference
            _warned_extra_obs.add(k)
            print(f'[obs] dropping {k}: produced by get_real_umi_obs_dict but absent '
                  'from this checkpoint\'s shape_meta')
    return {k: v for k, v in obs_dict_np.items() if k in wanted}


class PolicyImageConverter:
    """Apply the policy's crop, resize, and masks."""

    def __init__(self, out_size, mask_dir, gripper_mask=True):
        self.out_size = tuple(out_size)
        self.gripper_mask = gripper_mask
        mask_dir = pathlib.Path(mask_dir)
        self.valid_mask = cv2.imread(
            str(mask_dir / 'valid_area.png'), cv2.IMREAD_GRAYSCALE)
        self.gripper_seg_mask = cv2.imread(
            str(mask_dir / 'gripper_seg_mask.png'), cv2.IMREAD_GRAYSCALE)
        if self.valid_mask is None or self.gripper_seg_mask is None:
            raise FileNotFoundError(
                f'{mask_dir} must contain valid_area.png and gripper_seg_mask.png')
        if self.valid_mask.shape != (720, 960):
            raise ValueError(f'expected 960x720 masks, got {self.valid_mask.shape[::-1]}')
        if self.gripper_seg_mask.shape != self.valid_mask.shape:
            raise ValueError('valid-area and gripper masks have different shapes')

        mask_tf = get_image_transform(
            input_res=(960, 720), output_res=self.out_size, is_mask=True)
        self.valid_mask = mask_tf(self.valid_mask)
        self.gripper_seg_mask = mask_tf(self.gripper_seg_mask)
        self.image_tf = None
        self.input_res = None

    def forward(self, img):
        input_res = (img.shape[1], img.shape[0])
        if input_res != self.input_res:
            self.input_res = input_res
            self.image_tf = get_image_transform(
                input_res=input_res, output_res=self.out_size, bgr_to_rgb=False)
        out = np.ascontiguousarray(self.image_tf(img))
        if self.gripper_mask:
            out[self.gripper_seg_mask > 0] = 255
        out[self.valid_mask == 0] = 0
        return out


def solve_table_collision(ee_pose, gripper_width, height_threshold):
    finger_thickness = 25.5 / 1000
    keypoints = list()
    for dx in [-1, 1]:
        for dy in [-1, 1]:
            keypoints.append((dx * gripper_width / 2, dy * finger_thickness / 2, 0))
    keypoints = np.asarray(keypoints)
    rot_mat = st.Rotation.from_rotvec(ee_pose[3:6]).as_matrix()
    transformed_keypoints = np.transpose(rot_mat @ np.transpose(keypoints)) + ee_pose[:3]
    delta = max(height_threshold - np.min(transformed_keypoints[:, 2]), 0)
    ee_pose[2] += delta

def compose_policy_input_frame(obs_dict_np, scale=1):
    """Render the camera tensor handed to the policy as one BGR image.

    obs_dict_np['camera0_rgb'] is what predict_action() consumes, after the env's
    PolicyImageConverter (crop + resize + masks) and after get_real_umi_obs_dict
    converted it to TCHW float RGB in 0..1. Undoing only the tensor packing -- not the
    crop or the mask -- shows what the network actually sees, including its 2-step
    history side by side, oldest on the left.
    """
    imgs = obs_dict_np.get('camera0_rgb')
    if imgs is None:
        return None
    frames = []
    imgs = np.asarray(imgs)
    for t, chw in enumerate(imgs):
        hwc = np.moveaxis(chw, 0, -1)                    # CHW -> HWC
        bgr = np.ascontiguousarray(hwc[..., ::-1])       # RGB -> BGR for imshow
        bgr = np.clip(bgr * 255.0, 0, 255).astype(np.uint8)
        if scale != 1:
            bgr = cv2.resize(bgr, None, fx=scale, fy=scale,
                             interpolation=cv2.INTER_NEAREST)
        label = 't (latest)' if t == len(imgs) - 1 else f't-{len(imgs) - 1 - t}'
        cv2.rectangle(bgr, (0, 0), (bgr.shape[1], 22), (0, 0, 0), -1)
        cv2.putText(bgr, f'{label}  {chw.shape[2]}x{chw.shape[1]}', (6, 16),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.45, (255, 255, 255), 1, cv2.LINE_AA)
        frames.append(bgr)
    return np.hstack(frames)


def show_policy_input(obs_dict_np, scale=2, window='policy input'):
    """Display compose_policy_input_frame in a window."""
    frame = compose_policy_input_frame(obs_dict_np, scale=scale)
    if frame is None:
        return
    cv2.imshow(window, frame)
    _ = cv2.pollKey()


def dry_run_tag(dry_run):
    """Marker for user-facing choice points. Empty unless dry-run is on, so normal
    runs print exactly what they printed before."""
    return '  [DRY RUN - robot will NOT move]' if dry_run else ''


def report_dry_run_actions(this_target_poses, env, robots_config):
    """Print what an inference WOULD have commanded, without commanding it.

    Reports each step's displacement from where the robot actually is, so an
    out-of-distribution policy can be judged on the size of the motion it wants before
    any of it reaches the arm.
    """
    poses = np.asarray(this_target_poses)
    states = env.get_robot_state()
    for robot_idx in range(len(robots_config)):
        curr = np.asarray(states[robot_idx]['TargetTCPPose'])[:3]
        tgt = poses[:, robot_idx * 7: robot_idx * 7 + 3]
        grip = poses[:, robot_idx * 7 + 6]
        step_jump = np.linalg.norm(np.diff(tgt, axis=0), axis=1) if len(tgt) > 1 else np.zeros(1)
        from_now = np.linalg.norm(tgt - curr[None, :], axis=1)
        print(f'  [dry-run] robot{robot_idx}: {len(tgt)} steps | '
              f'displacement from current {from_now.min() * 1000:.0f}-'
              f'{from_now.max() * 1000:.0f} mm | max step-to-step '
              f'{step_jump.max() * 1000:.0f} mm | gripper '
              f'{grip.min():.1f}-{grip.max():.1f} mm')
        if from_now.max() > 0.15:
            print(f'  [dry-run] WARNING: would move up to '
                  f'{from_now.max() * 1000:.0f} mm from the current pose')

        # the raw chunk exactly as env.exec_actions would have received it
        chunk = poses[:, robot_idx * 7: robot_idx * 7 + 7]
        print(f'  [dry-run] raw action chunk robot{robot_idx} '
              f'{chunk.shape} = [x y z | rx ry rz | grip_mm], base frame, metres:')
        print(f'           {"step":>4}  {"x":>8} {"y":>8} {"z":>8} | '
              f'{"rx":>7} {"ry":>7} {"rz":>7} | {"grip":>6}   (d_from_now)')
        for i, row in enumerate(chunk):
            print(f'           {i:>4}  {row[0]:8.4f} {row[1]:8.4f} {row[2]:8.4f} | '
                  f'{row[3]:7.3f} {row[4]:7.3f} {row[5]:7.3f} | {row[6]:6.1f}   '
                  f'{from_now[i] * 1000:7.1f} mm')


def clamp_target_radius(target_poses, max_r, tcp_offsets):
    """Limit each target's FLANGE distance from the robot base to max_r metres.

    Guards the workspace-boundary (elbow) singularity. The arm chain ends at the
    flange; the TCP hangs tcp_offset metres past it along tool z, so the flange
    is what must stay inside reach (UR5e upper arm + forearm is ~0.82 m).
    Clamping the TCP is NOT enough: eval_rotate_box_umi_120 ep 14 held the TCP
    at 0.68 m, but the rotate maneuver pitched the tool until the flange swung
    out to 0.78 m, straightened the elbow, and the onboard IK flipped -- same
    flail as ep 13, ending only on a joint limit. Across all episodes, commanded
    flange <= 0.72 m kept |elbow| >= 0.8 rad; >= 0.75 m went straight-armed.

    The commanded position is translated radially so the flange lands on the
    sphere; orientation is untouched. Applied in the ROBOT base frame after all
    frame conversions and collision solving, so what is clamped is exactly what
    would be executed. Returns (possibly modified copy, number of clamped steps).
    """
    if max_r is None or not np.isfinite(max_r) or max_r <= 0:
        return target_poses, 0
    poses = np.asarray(target_poses).copy()
    n_clamped = 0
    for ri, tcp in enumerate(tcp_offsets):
        sl_p = slice(7 * ri, 7 * ri + 3)
        sl_r = slice(7 * ri + 3, 7 * ri + 6)
        for t in range(poses.shape[0]):
            tool_z = st.Rotation.from_rotvec(poses[t, sl_r]).apply([0.0, 0.0, tcp])
            flange = poses[t, sl_p] - tool_z
            r = np.linalg.norm(flange)
            if r > max_r:
                poses[t, sl_p] = flange * (max_r / r) + tool_z
                n_clamped += 1
    return poses, n_clamped


def solve_table_collision_mm(ee_pose, gripper_width_mm, height_threshold):
    """solve_table_collision with the gripper width given in MILLIMETRES.

    solve_table_collision builds finger keypoints at +/- gripper_width/2 and compares
    them against height_threshold, all in metres. gripper_target_pos and the action's
    gripper element are in the driver's millimetres, so passing them straight in put the
    keypoints tens of metres away, made the minimum keypoint Z hugely negative, and the
    correction then added metres to the commanded Z on every control cycle.
    """
    gripper_width_m = float(gripper_width_mm) / 1000.0
    assert 0.0 <= gripper_width_m <= 0.2, (
        f'gripper width {gripper_width_m:.3f} m is out of range for this gripper; '
        'a unit mix-up would silently corrupt the table-collision correction')
    return solve_table_collision(ee_pose, gripper_width_m, height_threshold)


def solve_ground_collision(ee_pose, height_threshold):
    finger_thickness = 0.0255
    gripper_width = 0.08
    keypoints = list()
    for dx in [-1, 1]:
        for dy in [-1, 1]:
            keypoints.append((dx * gripper_width / 2, dy * finger_thickness / 2, 0))
    # Add keypoints for camera
    camera_width = 0.06
    camera_height = 0.09
    camera_depth = 0.0225
    camera_offset = 0.13
    for dx in [-1, 1]:
        for dy in [1, -1]: # Real camera on -1, but safer to have both
            for dz in [-1, 1]:
                keypoints.append((dx * camera_width, dy * camera_height, -camera_offset + dz * camera_depth))
    keypoints = np.asarray(keypoints)
    rot_mat = st.Rotation.from_rotvec(ee_pose[3:6]).as_matrix()
    transformed_keypoints = np.transpose(rot_mat @ np.transpose(keypoints)) + ee_pose[:3]
    delta = max(height_threshold - np.min(transformed_keypoints[:, 2]), 0)
    ee_pose[2] += delta

def solve_husky_collision(ee_pose, husky_threshold):
    wrist_diameter = 0.08
    tip_to_wrist = -0.37
    keypoints = list()
    for dx in [-1, 1]:
        for dy in [-1, 1]:
            keypoints.append((dx * wrist_diameter / 2, dy * wrist_diameter / 2, tip_to_wrist))
    keypoints = np.asarray(keypoints)
    rot_mat = st.Rotation.from_rotvec(ee_pose[3:6]).as_matrix()
    transformed_keypoints = np.transpose(rot_mat @ np.transpose(keypoints)) + ee_pose[:3]
    delta = min(husky_threshold - np.max(transformed_keypoints[:, 1]), 0)
    ee_pose[1] += delta

def solve_sphere_collision(ee_poses, robots_config):
    num_robot = len(robots_config)
    this_that_mat = np.identity(4)
    this_that_mat[:3, 3] = np.array([0, 0.89, 0]) # TODO: very hacky now!!!!

    for this_robot_idx in range(num_robot):
        for that_robot_idx in range(this_robot_idx + 1, num_robot):
            this_ee_mat = pose_to_mat(ee_poses[this_robot_idx][:6])
            this_sphere_mat_local = np.identity(4)
            this_sphere_mat_local[:3, 3] = np.asarray(robots_config[this_robot_idx]['sphere_center'])
            this_sphere_mat_global = this_ee_mat @ this_sphere_mat_local
            this_sphere_center = this_sphere_mat_global[:3, 3]

            that_ee_mat = pose_to_mat(ee_poses[that_robot_idx][:6])
            that_sphere_mat_local = np.identity(4)
            that_sphere_mat_local[:3, 3] = np.asarray(robots_config[that_robot_idx]['sphere_center'])
            that_sphere_mat_global = this_that_mat @ that_ee_mat @ that_sphere_mat_local
            that_sphere_center = that_sphere_mat_global[:3, 3]

            distance = np.linalg.norm(that_sphere_center - this_sphere_center)
            threshold = robots_config[this_robot_idx]['sphere_radius'] + robots_config[that_robot_idx]['sphere_radius']
            # print(that_sphere_center, this_sphere_center)
            if distance < threshold:
                print('avoid collision between two arms')
                half_delta = (threshold - distance) / 2
                normal = (that_sphere_center - this_sphere_center) / distance
                this_sphere_mat_global[:3, 3] -= half_delta * normal
                that_sphere_mat_global[:3, 3] += half_delta * normal
                
                ee_poses[this_robot_idx][:6] = mat_to_pose(this_sphere_mat_global @ np.linalg.inv(this_sphere_mat_local))
                ee_poses[that_robot_idx][:6] = mat_to_pose(np.linalg.inv(this_that_mat) @ that_sphere_mat_global @ np.linalg.inv(that_sphere_mat_local))

@click.command()
@click.option('--input', '-i', required=True, help='Path to checkpoint')
@click.option('--output', '-o', required=True, help='Directory to save recording')
@click.option('--robot_config', '-rc',
              default=os.path.join(os.path.dirname(os.path.abspath(__file__)),
                                   'eval_robots_config.yaml'),
              show_default=True,
              help='Path to robot_config yaml file. Defaults to the copy sitting next '
                   'to this script, never the one inside the upstream checkout.')
@click.option('--match_dataset', '-m', default=None, help='Dataset used to overlay and adjust initial condition')
@click.option('--match_episode', '-me', default=None, type=int, help='Match specific episode from the match dataset')
@click.option('--match_camera', '-mc', default=0, type=int)
@click.option('--camera_reorder', '-cr', default='0')
@click.option('--vis_camera_idx', default=0, type=int, help="Which RealSense camera to visualize.")
@click.option('--init_joints', '-j', is_flag=True, default=False, help="Whether to initialize robot joint configuration in the beginning.")
@click.option('--steps_per_inference', '-si', default=6, type=int, help="Action horizon for inference.")
@click.option('--max_duration', '-md', default=2000000, help='Max duration for each epoch in seconds.')
@click.option('--frequency', '-f', default=10, type=float, help="Control frequency in Hz.")
@click.option('--command_latency', '-cl', default=0.01, type=float, help="Latency between receiving SapceMouse command to executing on Robot in Sec.")
@click.option('-nm', '--no_mirror', is_flag=True, default=False)
@click.option('-sf', '--sim_fov', type=float, default=None)
@click.option('-ci', '--camera_intrinsics', type=str, default=None)
@click.option('--mirror_swap', is_flag=True, default=False)
@click.option('-cc', '--center_crop', is_flag=True, default=False,
              help='Apply the policy center-crop, resize, and masks. Ignored if '
                   '--sim_fov is set.')
@click.option('--cpu_video', is_flag=True, default=False,
              help='Record with the CPU h264 encoder instead of hevc_nvenc. Use when '
                   'nvenc fails to initialise CUDA in the forked recorder process.')
@click.option('--task', 'task_file', type=str, default=None,
              help='tasks/*.yaml with per-task gripper widths and thresholds. '
                   'Explicit gripper flags override it.')
@click.option('--gripper_open_mm', type=float, default=None,
              help='Commanded width for the OPEN state of a binary policy, mm. Jaws '
                   'end up ~5 mm tighter (driver offset). Default: the upper bound.')
@click.option('--gripper_close_mm', type=float, default=None,
              help='Commanded width for the CLOSED state of a binary policy, mm. Set '
                   'just under the object diameter, e.g. 78 to grip a 75 mm can.')
@click.option('--show_policy_img', is_flag=True, default=False,
              help='Open a window showing the exact camera tensor fed to the policy, '
                   'after center crop, resize and gripper mask.')
@click.option('--dry_run', is_flag=True, default=False,
              help='Run the full policy loop but never command the robot. Prints what '
                   'each inference WOULD have sent, so an out-of-distribution policy '
                   'can be inspected with zero motion.')
@click.option('--no_gripper_mask', is_flag=True, default=False,
              help='Skip the white gripper mask. The black valid-area mask remains.')
@click.option('--mask_dir',
              default=lambda: os.environ.get('MASK_DIR', DEFAULT_MASK_DIR),
              help='Directory containing valid_area.png and gripper_seg_mask.png.')
@click.option('--inference-augmentation/--no-inference-augmentation',
              default=None,
              help='Enable or disable random crop, ColorJitter, and Gaussian noise at '
                   'inference. CLI overrides INFERENCE_AUGMENTATION; default is on.')
@click.option('--clamp_radius', type=float,
              default=lambda: os.environ.get('UMI_CLAMP_RADIUS'),
              help='Max commanded FLANGE distance from the robot base, metres (the '
                   'TCP may stick out farther; the flange is what runs out of reach). '
                   'Targets beyond it are translated radially back to the sphere, '
                   'keeping the arm off the full-extension (elbow) singularity. CLI '
                   'overrides the UMI_CLAMP_RADIUS env var; unset = disabled. 0.70 '
                   'fits the UR5e: recorded episodes stayed well-conditioned up to '
                   '0.72 and flailed from 0.75.')
def main(input, output, robot_config,
    match_dataset, match_episode, match_camera,
    camera_reorder,
    vis_camera_idx, init_joints,
    steps_per_inference, max_duration,
    frequency, command_latency,
    no_mirror, sim_fov, camera_intrinsics, mirror_swap,
    center_crop, no_gripper_mask, mask_dir, dry_run, cpu_video,
    show_policy_img, inference_augmentation,
    gripper_open_mm, gripper_close_mm, task_file, clamp_radius):
    global UMI_GRIPPER_BINARY, UMI_GRIPPER_OPEN_MM, UMI_GRIPPER_CLOSE_MM
    # Upstream leaves this at 1, which with use_meters=False means the teleop path
    # would clip width commands to 1 mm -- effectively always shut. Units here are the
    # driver's millimetres, so this gripper's full travel is 80.
    max_gripper_width = UMI_GRIPPER_MAX_WIDTH_MM
    gripper_speed = UMI_GRIPPER_SPEED_MM_S   # mm/s, see constant above
    inference_augmentation = get_inference_augmentation(inference_augmentation)
    t0 = time.time()

    # Resolve everything the user passed before chdir, then run from the upstream
    # checkout the way robot_launch.sh does (relative paths inside it must resolve).
    input = str(pathlib.Path(input).expanduser().absolute())
    output = str(pathlib.Path(output).expanduser().absolute())
    robot_config = str(pathlib.Path(robot_config).expanduser().absolute())
    if match_dataset is not None:
        match_dataset = str(pathlib.Path(match_dataset).expanduser().absolute())
    if camera_intrinsics is not None:
        camera_intrinsics = str(pathlib.Path(camera_intrinsics).expanduser().absolute())
    os.chdir(UMI_ROOT)

    # load robot config file
    robot_config_data = yaml.safe_load(open(os.path.expanduser(robot_config), 'r'))
    
    # load left-right robot relative transform
    tx_left_right = np.array(robot_config_data['tx_left_right'])
    tx_robot1_robot0 = tx_left_right
    
    robots_config = robot_config_data['robots']
    grippers_config = robot_config_data['grippers']
    for i, rc in enumerate(robots_config):
        print(f"[config] robot{i}: obs_latency={rc['robot_obs_latency']} "
              f"action_latency={rc['robot_action_latency']} tcp={rc['tcp_offset']}")
    for i, gc in enumerate(grippers_config):
        print(f"[config] gripper{i}: obs_latency={gc['gripper_obs_latency']} "
              f"action_latency={gc['gripper_action_latency']}")

    # load checkpoint
    ckpt_path = input
    if not ckpt_path.endswith('.ckpt'):
        ckpt_path = os.path.join(ckpt_path, 'checkpoints', 'latest.ckpt')
    payload = torch.load(open(ckpt_path, 'rb'), map_location='cpu', pickle_module=dill)
    cfg = payload['cfg']
    cfg.policy.obs_encoder._target_ = 'inference_obs_encoder.TimmObsEncoder'
    print("checkpoint:", ckpt_path)
    print("model_name:", cfg.policy.obs_encoder.model_name)

    # This file only handles the gripper_closed flavour of shape_meta. A checkpoint
    # using the upstream robot0_gripper_width key would silently get the conversion
    # applied twice, so refuse it here rather than halfway through an episode.
    obs_keys = set(cfg.task.shape_meta['obs'].keys())
    assert 'robot0_gripper_closed' in obs_keys, (
        f'Expected robot0_gripper_closed in shape_meta obs, got {sorted(obs_keys)}. '
        'If this checkpoint uses robot0_gripper_width, run upstream eval_real.py '
        'instead - this copy exists only for the gripper_closed conversion.')
    assert 'robot0_gripper_width' not in obs_keys, (
        'shape_meta has both gripper_closed and gripper_width; unhandled.')
    print(f'gripper: closed<->width over 0-{UMI_GRIPPER_MAX_WIDTH_MM:.0f} mm, '
          f'{"binary" if UMI_GRIPPER_BINARY else "continuous"}, '
          f'driver={_LocalGripperController.__module__}')
    print(f'gripper: commands bounded to [{UMI_GRIPPER_CMD_MIN_MM:.1f}, '
          f'{UMI_GRIPPER_CMD_MAX_MM:.1f}] mm '
          f'(jaws ~[{max(0.0, UMI_GRIPPER_CMD_MIN_MM - 5):.1f}, '
          f'{UMI_GRIPPER_CMD_MAX_MM - 5:.1f}] mm after the driver offset)')
    print("dataset_path:", cfg.task.dataset.dataset_path)

    # setup experiment
    dt = 1/frequency
    execute_place = False 
    
    obs_res = get_real_obs_resolution(cfg.task.shape_meta)
    # load fisheye converter
    fisheye_converter = None
    if sim_fov is not None:
        assert camera_intrinsics is not None
        opencv_intr_dict = parse_fisheye_intrinsics(
            json.load(open(camera_intrinsics, 'r')))
        fisheye_converter = FisheyeRectConverter(
            **opencv_intr_dict,
            out_size=obs_res,
            out_fov=sim_fov
        )
    elif center_crop:
        fisheye_converter = PolicyImageConverter(
            out_size=obs_res,
            mask_dir=mask_dir,
            gripper_mask=not no_gripper_mask,
        )
        print('policy image preprocessing: crop, resize, white gripper, black invalid area')

    if cpu_video:
        # bimanual_umi_env.py:161 hardcodes VideoRecorder.create_hevc_nvenc. nvenc needs
        # its own CUDA context inside the forked recorder process, and when that fails
        # (CUDA_ERROR_NOT_INITIALIZED) the recorder dies, stops draining img_queue, and
        # UvcCamera then dies with queue.Full -- taking the camera down mid-run. Swapping
        # the constructor on the class avoids touching the upstream file.
        from umi.real_world.video_recorder import VideoRecorder as _VR

        def _cpu_h264(cls, fps, input_pix_fmt='bgr24', bit_rate=None, **kwargs):
            # h264 is quality-driven (crf), so bit_rate is dropped rather than passed on
            return cls.create_h264(fps=fps, input_pix_fmt=input_pix_fmt, **kwargs)

        _VR.create_hevc_nvenc = classmethod(_cpu_h264)
        print('video: recording with CPU h264 (nvenc disabled)')

    # Preflight, before anything is powered up or connected. Both of these failed the
    # hard way on 2026-08-09: a TCP mismatch lunged the arm at startup, and a
    # checkpoint/code mismatch then crashed the run with the hardware already live.
    if UMI_GRIPPER_BINARY is None:
        UMI_GRIPPER_BINARY = detect_gripper_binary(payload)
    else:
        print('[preflight] gripper mode forced by UMI_GRIPPER_BINARY: '
              f'{"binary" if UMI_GRIPPER_BINARY else "continuous"}')

    if task_file is not None:
        _task_cfg, _task_grip = load_task_config(task_file)
        apply_task_gripper_settings(_task_grip)
        # CLI flags win; the file only supplies what was not given explicitly
        if gripper_open_mm is None:
            gripper_open_mm = _task_grip.get('open_mm')
        if gripper_close_mm is None:
            gripper_close_mm = _task_grip.get('close_mm')

    UMI_GRIPPER_OPEN_MM = gripper_open_mm
    UMI_GRIPPER_CLOSE_MM = gripper_close_mm
    for label, val in (('--gripper_open_mm', UMI_GRIPPER_OPEN_MM),
                       ('--gripper_close_mm', UMI_GRIPPER_CLOSE_MM)):
        if val is None:
            continue
        assert UMI_GRIPPER_CMD_MIN_MM <= val <= UMI_GRIPPER_CMD_MAX_MM, (
            f'{label}={val} mm is outside the command bounds '
            f'[{UMI_GRIPPER_CMD_MIN_MM}, {UMI_GRIPPER_CMD_MAX_MM}] and would be '
            'clipped. Widen them with UMI_GRIPPER_CMD_MIN_MM / UMI_GRIPPER_CMD_MAX_MM.')
        if not UMI_GRIPPER_BINARY:
            print(f'[preflight] WARNING: {label} is set but this policy is continuous; '
                  'the endpoints are ignored and width is interpolated instead.')
    if UMI_GRIPPER_BINARY:
        o = (UMI_GRIPPER_OPEN_MM if UMI_GRIPPER_OPEN_MM is not None
             else UMI_GRIPPER_CMD_MAX_MM)
        c = (UMI_GRIPPER_CLOSE_MM if UMI_GRIPPER_CLOSE_MM is not None
             else UMI_GRIPPER_CMD_MIN_MM)
        print(f'[preflight] binary endpoints: open {o:.1f} mm '
              f'(jaws ~{o - UMI_GRIPPER_OFFSET_MM:.1f}), close {c:.1f} mm '
              f'(jaws ~{c - UMI_GRIPPER_OFFSET_MM:.1f}) | thresholds obs '
              f'{UMI_GRIPPER_OBS_THRESHOLD} action {UMI_GRIPPER_ACTION_THRESHOLD}')

    if clamp_radius is not None and np.isfinite(clamp_radius) and clamp_radius > 0:
        print(f'[preflight] radius clamp ACTIVE: commanded FLANGE held within '
              f'{clamp_radius:g} m of the robot base (--clamp_radius)')
    else:
        clamp_radius = None

    preflight_check_camera()
    preflight_check_policy_cfg(cfg)
    if UMI_FRAME_FIX:
        validate_rollout_frame_conversion()
        print('[preflight] UMI policy/robot frame conversion ACTIVE and verified '
              '(disable with UMI_FRAME_FIX=0)')
    elif UMI_TOOL_ROT_DEG != 0:
        print(f'[preflight] EXPERIMENTAL tool rotation active: Rz('
              f'{UMI_TOOL_ROT_DEG:+.0f} deg) mode={UMI_TOOL_ROT_MODE} '
              '(UMI_FRAME_FIX=0 + UMI_TOOL_ROT_DEG)')
    else:
        print('[preflight] UMI policy/robot frame conversion DISABLED '
              '(UMI_FRAME_FIX=0) -- raw frames, expect the right<->down swap')
    preflight_check_tcp(robots_config)

    print(f'[timing] frequency={frequency:g} Hz (action step dt={1/frequency:.3f} s), '
          f'steps_per_inference={steps_per_inference} '
          f'-> inference every {steps_per_inference/frequency:.2f} s; '
          f'obs frame pair spaced {1/frequency:.3f} s apart')
    with SharedMemoryManager() as shm_manager:
        with Spacemouse(shm_manager=shm_manager) as sm, \
            KeystrokeCounter() as key_counter, \
            BimanualUmiEnv(
                output_dir=output,
                robots_config=robots_config,
                grippers_config=grippers_config,
                frequency=frequency,
                obs_image_resolution=obs_res,
                obs_float32=True,
                camera_reorder=[int(x) for x in camera_reorder],
                init_joints=init_joints,
                enable_multi_cam_vis=True,
                # latency
                camera_obs_latency=0.17,
                # obs
                camera_obs_horizon=cfg.task.shape_meta.obs.camera0_rgb.horizon,
                robot_obs_horizon=cfg.task.shape_meta.obs.robot0_eef_pos.horizon,
                # upstream reads robot0_gripper_width.horizon; this checkpoint's
                # shape_meta names the key robot0_gripper_closed instead
                gripper_obs_horizon=cfg.task.shape_meta.obs.robot0_gripper_closed.horizon,
                no_mirror=no_mirror,
                fisheye_converter=fisheye_converter,
                mirror_swap=mirror_swap,
                # action
                max_pos_speed=2.0,
                max_rot_speed=6.0,
                shm_manager=shm_manager) as env:
            cv2.setNumThreads(2)
            print("Waiting for camera")
            time.sleep(1.0)

            # load match_dataset
            episode_first_frame_map = dict()
            match_replay_buffer = None
            if match_dataset is not None:
                match_dir = pathlib.Path(match_dataset)
                match_zarr_path = match_dir.joinpath('replay_buffer.zarr')
                match_replay_buffer = ReplayBuffer.create_from_path(str(match_zarr_path), mode='r')
                match_video_dir = match_dir.joinpath('videos')
                for vid_dir in match_video_dir.glob("*/"):
                    episode_idx = int(vid_dir.stem)
                    match_video_path = vid_dir.joinpath(f'{match_camera}.mp4')
                    if match_video_path.exists():
                        img = None
                        with av.open(str(match_video_path)) as container:
                            stream = container.streams.video[0]
                            for frame in container.decode(stream):
                                img = frame.to_ndarray(format='rgb24')
                                break

                        episode_first_frame_map[episode_idx] = img
            print(f"Loaded initial frame for {len(episode_first_frame_map)} episodes")

            # creating model
            # have to be done after fork to prevent 
            # duplicating CUDA context with ffmpeg nvenc
            cls = hydra.utils.get_class(cfg._target_)
            print('Loading workspace...')
            workspace = cls(cfg)
            workspace: BaseWorkspace
            workspace.load_payload(payload, exclude_keys=None, include_keys=None)

            policy = workspace.model
            if cfg.training.use_ema:
                policy = workspace.ema_model
            policy.num_inference_steps = 16 # DDIM inference iterations
            policy.obs_encoder.inference_augmentation = inference_augmentation
            print('inference augmentation:',
                  'enabled' if inference_augmentation else 'disabled')
            obs_pose_rep = cfg.task.pose_repr.obs_pose_repr
            action_pose_repr = cfg.task.pose_repr.action_pose_repr
            print('obs_pose_rep', obs_pose_rep)
            print('action_pose_repr', action_pose_repr)


            device = torch.device('cuda')
            policy.eval().to(device)

            print("Warming up policy inference")
            obs = env.get_obs()
            # The camera passed preflight before the env reset the capture card, so a
            # black obs HERE means the reset/reopen wedged the card, not the GoPro.
            _im = np.asarray(obs['camera0_rgb'][-1])
            _mx = float(_im.max()) * (255.0 if _im.dtype != np.uint8 else 1.0)
            print(f'[obs] camera0_rgb after env start: mean='
                  f'{float(_im.mean()) * (255.0 if _im.dtype != np.uint8 else 1.0):.1f} '
                  f'max={_mx:.0f} dtype={_im.dtype}')
            if _mx < 12:
                raise SystemExit(
                    '[obs] camera turned BLACK after the env brought it up, although '
                    'preflight saw a live signal.\nThe capture card is wedged from the '
                    'reset. Fix: unplug/replug the Elgato USB (or power-cycle the '
                    'GoPro HDMI), then rerun.')

            policy_obs = robot_obs_to_training_frame(obs, len(robots_config))
            episode_start_pose = list()
            for robot_id in range(len(robots_config)):
                pose = np.concatenate([
                    policy_obs[f'robot{robot_id}_eef_pos'],
                    policy_obs[f'robot{robot_id}_eef_rot_axis_angle']
                ], axis=-1)[-1]
                episode_start_pose.append(pose)
            with torch.no_grad():
                policy.reset()
                add_gripper_closed_obs(policy_obs, len(robots_config))
                obs_dict_np = get_real_umi_obs_dict(
                    env_obs=policy_obs, shape_meta=cfg.task.shape_meta,
                    obs_pose_repr=obs_pose_rep,
                    tx_robot1_robot0=tx_robot1_robot0,
                    episode_start_pose=episode_start_pose)
                obs_dict_np = filter_obs_dict(obs_dict_np, cfg.task.shape_meta)
                if show_policy_img:
                    show_policy_input(obs_dict_np)
                obs_dict = dict_apply(obs_dict_np,
                    lambda x: torch.from_numpy(x).unsqueeze(0).to(device))
                result = policy.predict_action(obs_dict)
                action = result['action_pred'][0].detach().to('cpu').numpy()
                assert action.shape[-1] == 10 * len(robots_config)
                action = get_real_umi_action(action, policy_obs, action_pose_repr)
                assert action.shape[-1] == 7 * len(robots_config)
                action = training_actions_to_robot_frame(action, len(robots_config), env_obs=policy_obs)
                action = convert_action_gripper(action, len(robots_config))
                del result

            print('Ready!' + dry_run_tag(dry_run))
            while True:
                # ========= human control loop ==========
                print("Human in control!" + dry_run_tag(dry_run))
                if dry_run:
                    print("  DRY RUN: pressing C hands over to the policy, which will\n"
                          "  run inference and print the actions it would send.\n"
                          "  Nothing is sent to the arm. Teleop below still moves it.")
                robot_states = env.get_robot_state()
                target_pose = np.stack([rs['TargetTCPPose'] for rs in robot_states])

                gripper_states = env.get_gripper_state()
                gripper_target_pos = np.asarray([gs['gripper_position'] for gs in gripper_states])
                
                control_robot_idx_list = [0]

                t_start = time.monotonic()
                iter_idx = 0
                while True:
                    # calculate timing
                    t_cycle_end = t_start + (iter_idx + 1) * dt
                    t_sample = t_cycle_end - command_latency
                    t_command_target = t_cycle_end + dt

                    # pump obs
                    obs = env.get_obs()

                    # visualize
                    episode_id = env.replay_buffer.n_episodes
                    vis_img = obs[f'camera{match_camera}_rgb'][-1]
                    match_episode_id = episode_id
                    if match_episode is not None:
                        match_episode_id = match_episode
                    if match_episode_id in episode_first_frame_map:
                        match_img = episode_first_frame_map[match_episode_id]
                        ih, iw, _ = match_img.shape
                        oh, ow, _ = vis_img.shape
                        tf = get_image_transform(
                            input_res=(iw, ih), 
                            output_res=(ow, oh), 
                            bgr_to_rgb=False)
                        match_img = tf(match_img).astype(np.float32) / 255
                        vis_img = (vis_img + match_img) / 2
                    
                    obs_left_img = obs['camera0_rgb'][-1]
                    obs_right_img = obs['camera0_rgb'][-1]
                    vis_img = np.concatenate([obs_left_img, obs_right_img, vis_img], axis=1)
                    
                    text = f'Episode: {episode_id}'
                    cv2.putText(
                        vis_img,
                        text,
                        (10,20),
                        fontFace=cv2.FONT_HERSHEY_SIMPLEX,
                        fontScale=0.5,
                        lineType=cv2.LINE_AA,
                        thickness=3,
                        color=(0,0,0)
                    )
                    cv2.putText(
                        vis_img,
                        text,
                        (10,20),
                        fontFace=cv2.FONT_HERSHEY_SIMPLEX,
                        fontScale=0.5,
                        thickness=1,
                        color=(255,255,255)
                    )
                    cv2.imshow('default', vis_img[...,::-1])
                    _ = cv2.pollKey()
                    press_events = key_counter.get_press_events()
                    start_policy = False
                    for key_stroke in press_events:
                        if key_stroke == KeyCode(char='q'):
                            # Exit program
                            debug_video.close()
                            env.end_episode()
                            exit(0)
                        elif key_stroke == KeyCode(char='c'):
                            # Exit human control loop
                            # hand control over to the policy
                            if dry_run:
                                print('DRY RUN: starting policy inference only; '
                                      'no actions will be sent to the robot.')
                            start_policy = True
                        elif key_stroke == KeyCode(char='e'):
                            # Next episode
                            if match_episode is not None:
                                match_episode = min(match_episode + 1, env.replay_buffer.n_episodes-1)
                        elif key_stroke == KeyCode(char='w'):
                            # Prev episode
                            if match_episode is not None:
                                match_episode = max(match_episode - 1, 0)
                        elif key_stroke == KeyCode(char='m'):
                            # move the robot to the match episode's start pose.
                            # NOTE: the key listener is global (pynput) -- this fires
                            # even when typing in another window.
                            if match_replay_buffer is None:
                                print("'m' pressed but no --match_dataset loaded; "
                                      'ignoring (would move the robot).')
                                continue
                            duration = 3.0
                            ep = match_replay_buffer.get_episode(match_episode_id)

                            for robot_idx in range(1):
                                pos = ep[f'robot{robot_idx}_eef_pos'][0]
                                rot = ep[f'robot{robot_idx}_eef_rot_axis_angle'][0]
                                grip = ep[f'robot{robot_idx}_gripper_width'][0]
                                pose = np.concatenate([pos, rot])
                                env.robots[robot_idx].servoL(pose, duration=duration)
                                env.grippers[robot_idx].schedule_waypoint(grip, target_time=time.time() + duration)
                                target_pose[robot_idx] = pose
                                gripper_target_pos[robot_idx] = grip
                            time.sleep(duration)

                        elif key_stroke == Key.backspace:
                            if click.confirm('Are you sure to drop an episode?'):
                                env.drop_episode()
                                key_counter.clear()
                        elif key_stroke == KeyCode(char='a'):
                            control_robot_idx_list = list(range(target_pose.shape[0]))
                        elif key_stroke == KeyCode(char='1'):
                            control_robot_idx_list = [0]
                        elif key_stroke == KeyCode(char='2'):
                            control_robot_idx_list = [1]
                        elif key_stroke == KeyCode(char='h'):
                            target_pose = np.copy(DEFAULT_HOME_POSE)                
                        elif key_stroke == KeyCode(char='t'):
                            print(f"Gripper Pose: {np.asarray([gs['gripper_position'] for gs in env.get_gripper_state()])}")
                            print(f"Current Pose: {np.stack([rs['TargetTCPPose'] for rs in env.get_robot_state()]).tolist()}")
                    if start_policy:
                        break

                    precise_wait(t_sample)
                    # get teleop command
                    sm_state = sm.get_motion_state_transformed()
                    # print(sm_state)
                    dpos = sm_state[:3] * (0.1 / frequency) # (0.5 / frequency)
                    drot_xyz = sm_state[3:] * (0 / frequency) # (1.5 / frequency)

                    drot = st.Rotation.from_euler('xyz', drot_xyz)
                    for robot_idx in control_robot_idx_list:
                        target_pose[robot_idx, :3] += dpos
                        target_pose[robot_idx, 3:] = (drot * st.Rotation.from_rotvec(
                            target_pose[robot_idx, 3:])).as_rotvec()

                    dpos = 0
                    if sm.is_button_pressed(0):
                        # close gripper
                        dpos = -gripper_speed / frequency
                    if sm.is_button_pressed(1):
                        dpos = gripper_speed / frequency
                    for robot_idx in control_robot_idx_list:
                        gripper_target_pos[robot_idx] = np.clip(gripper_target_pos[robot_idx] + dpos,
                            UMI_GRIPPER_CMD_MIN_MM, UMI_GRIPPER_CMD_MAX_MM)  # keep teleop off the stops too

                    # solve collision with table
                    for robot_idx in control_robot_idx_list:
                        solve_table_collision_mm(
                            ee_pose=target_pose[robot_idx],
                            gripper_width_mm=gripper_target_pos[robot_idx],
                            height_threshold=robots_config[robot_idx]['height_threshold'])                    
                    # solve collison between two robots
                    solve_sphere_collision(
                        ee_poses=target_pose,
                        robots_config=robots_config
                    )

                    action = np.zeros((7 * target_pose.shape[0],))

                    for robot_idx in range(target_pose.shape[0]):
                        action[7 * robot_idx + 0: 7 * robot_idx + 6] = target_pose[robot_idx]
                        action[7 * robot_idx + 6] = gripper_target_pos[robot_idx]


                    # execute teleop command
                    env.exec_actions(
                        actions=[action], 
                        timestamps=[t_command_target-time.monotonic()+time.time()],
                        compensate_latency=False)
                    precise_wait(t_cycle_end)
                    iter_idx += 1
                
                # ========== policy control loop ==============
                try:
                    # start episode
                    policy.reset()
                    start_delay = 1.0
                    eval_t_start = time.time() + start_delay
                    t_start = time.monotonic() + start_delay
                    env.start_episode(eval_t_start)
                    # debug videos land next to the env's own recording in
                    # videos/<episode>/: policy_input.mp4 and final_im.mp4, one frame
                    # per inference
                    debug_video.start(
                        os.path.join(output, 'videos',
                                     str(env.replay_buffer.n_episodes)),
                        fps=frequency / steps_per_inference)

                    # get current pose
                    obs = env.get_obs()
                    policy_obs = robot_obs_to_training_frame(obs, len(robots_config))
                    episode_start_pose = list()
                    for robot_id in range(len(robots_config)):
                        pose = np.concatenate([
                            policy_obs[f'robot{robot_id}_eef_pos'],
                            policy_obs[f'robot{robot_id}_eef_rot_axis_angle']
                        ], axis=-1)[-1]
                        episode_start_pose.append(pose)

                    # wait for 1/30 sec to get the closest frame actually
                    # reduces overall latency
                    frame_latency = 1/60
                    precise_wait(eval_t_start - frame_latency, time_func=time.time)
                    print("Started!")
                    iter_idx = 0
                    perv_target_pose = None
                    while True:
                        # calculate timing
                        t_cycle_end = t_start + (iter_idx + steps_per_inference) * dt

                        # get obs
                        obs = env.get_obs()
                        obs_timestamps = obs['timestamp']
                        print(f'Obs latency {time.time() - obs_timestamps[-1]}')

                        # run inference
                        with torch.no_grad():
                            s = time.time()
                            policy_obs = robot_obs_to_training_frame(
                                obs, len(robots_config))
                            add_gripper_closed_obs(policy_obs, len(robots_config))
                            obs_dict_np = get_real_umi_obs_dict(
                                env_obs=policy_obs, shape_meta=cfg.task.shape_meta,
                                obs_pose_repr=obs_pose_rep,
                                tx_robot1_robot0=tx_robot1_robot0,
                                episode_start_pose=episode_start_pose)
                            obs_dict_np = filter_obs_dict(obs_dict_np, cfg.task.shape_meta)
                            debug_video.write(
                                'policy_input',
                                compose_policy_input_frame(obs_dict_np, scale=1))
                            if show_policy_img:
                                show_policy_input(obs_dict_np)
                            obs_dict = dict_apply(obs_dict_np,
                                lambda x: torch.from_numpy(x).unsqueeze(0).to(device))
                            result = policy.predict_action(obs_dict)
                            raw_action = result['action_pred'][0].detach().to('cpu').numpy()
                            action = get_real_umi_action(
                                raw_action, policy_obs, action_pose_repr)
                            action = training_actions_to_robot_frame(
                                action, len(robots_config), env_obs=policy_obs)
                            action = convert_action_gripper(action, len(robots_config))
                            print("obs: ", obs_dict['robot0_gripper_closed'])
                            print("act: ", action[:, -1])
                            # if obs_dict['robot0_gripper_closed'][:, -1].mean() > 0.5:
                            #     print("gripper closed")
                            #     import pdb; pdb.set_trace()
                            print()
                            # import pdb; pdb.set_trace()
                            print('Inference latency:', time.time() - s)
                        
                        # convert policy action to env actions
                        this_target_poses = action
                        assert this_target_poses.shape[1] == len(robots_config) * 7
                        for target_pose in this_target_poses:
                            for robot_idx in range(len(robots_config)):
                                solve_table_collision_mm(
                                    ee_pose=target_pose[robot_idx * 7: robot_idx * 7 + 6],
                                    gripper_width_mm=target_pose[robot_idx * 7 + 6],
                                    height_threshold=robots_config[robot_idx]['height_threshold']
                                )
                           
                            # solve collison between two robots
                            solve_sphere_collision(
                                ee_poses=target_pose.reshape([len(robots_config), -1]),
                                robots_config=robots_config
                            )

                        this_target_poses, _n_rad = clamp_target_radius(
                            this_target_poses, clamp_radius,
                            [rc['tcp_offset'] for rc in robots_config])
                        if _n_rad:
                            print(f'[radius-clamp] {_n_rad}/{len(this_target_poses)} '
                                  f'steps beyond {clamp_radius:g} m, pulled back')

                        # deal with timing
                        # the same step actions are always the target for
                        action_timestamps = (np.arange(len(action), dtype=np.float64)
                            ) * dt + obs_timestamps[-1]
                        action_exec_latency = 0.01
                        curr_time = time.time()
                        is_new = action_timestamps > (curr_time + action_exec_latency)
                        if np.sum(is_new) == 0:
                            # exceeded time budget, still do something
                            this_target_poses = this_target_poses[[-1]]
                            # schedule on next available step
                            next_step_idx = int(np.ceil((curr_time - eval_t_start) / dt))
                            action_timestamp = eval_t_start + (next_step_idx) * dt
                            print('Over budget', action_timestamp - curr_time)
                            action_timestamps = np.array([action_timestamp])
                        else:
                            this_target_poses = this_target_poses[is_new]
                            action_timestamps = action_timestamps[is_new]

                        # execute actions
                        if dry_run:
                            report_dry_run_actions(this_target_poses, env, robots_config)
                        else:
                            env.exec_actions(
                                actions=this_target_poses,
                                timestamps=action_timestamps,
                                compensate_latency=True
                            )
                            print(f"Submitted {len(this_target_poses)} steps of actions.")

                        # visualize
                        episode_id = env.replay_buffer.n_episodes
                        obs_left_img = obs['camera0_rgb'][-1]
                        obs_right_img = obs['camera0_rgb'][-1]
                        vis_img = np.concatenate([obs_left_img, obs_right_img], axis=1)
                        text = 'Episode: {}, Time: {:.1f}'.format(
                            episode_id, time.monotonic() - t_start
                        )
                        cv2.putText(
                            vis_img,
                            text,
                            (10,20),
                            fontFace=cv2.FONT_HERSHEY_SIMPLEX,
                            fontScale=0.5,
                            thickness=1,
                            color=(255,255,255)
                        )
                        cv2.imshow('default', vis_img[...,::-1])

                        _ = cv2.pollKey()
                        press_events = key_counter.get_press_events()
                        stop_episode = False
                        for key_stroke in press_events:
                            if key_stroke == KeyCode(char='s'):
                                # Stop episode
                                # Hand control back to human
                                print('Stopped.' + dry_run_tag(dry_run))
                                stop_episode = True

                        t_since_start = time.time() - eval_t_start
                        if t_since_start > max_duration:
                            print("Max Duration reached.")
                            stop_episode = True
                        if stop_episode:
                            debug_video.close()
                            env.end_episode()
                            break

                        # wait for execution
                        precise_wait(t_cycle_end - frame_latency)
                        iter_idx += steps_per_inference

                except KeyboardInterrupt:
                    print("Interrupted!")
                    # stop robot.
                    debug_video.close()
                    env.end_episode()
                
                print("Stopped.")



# %%
if __name__ == '__main__':
    main()
