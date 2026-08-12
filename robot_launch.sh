#!/bin/bash
# Local equivalent of demo_universal_manipulation_interface/robot_launch.sh, running
# eval_real_local.py (this folder) against the chili_place_plate policy.
#
# Nothing in the upstream checkout is modified; eval_real_local.py puts it on sys.path
# and chdir's into it, so relative paths inside the repo still resolve.
set -e

HERE="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
PY=/home/amiga-bak/miniconda3/envs/umi/bin/python

# Elgato capture card reset needs write access to the USB node, and the node number
# changes on every reset, so the blanket form is the reliable one.
sudo chmod -R 777 /dev/bus/usb
# U2D2 serial adapter for the UMI gripper
sudo chmod 666 /dev/ttyUSB0

# DRY_RUN=1 (the default) runs policy inference and prints the actions it would send,
# without commanding the arm. Teleop still moves the robot normally; only the policy's
# output is withheld. Set DRY_RUN=0 to let the policy actually drive the robot.
#   DRY_RUN=0 ./robot_launch.sh
# Task selection first: the task yaml names the checkpoint to use.
TASK="${TASK:-chili_can}"

# Checkpoint precedence: CKPT env var > `policy:` in tasks/$TASK.yaml > error.
# Accepts a bare name, policies/<name>, or <name>.ckpt. Output goes to
# data/eval_<CKPT>, one replay buffer per checkpoint.
#   CKPT=chili_place_plate_umi_binary_100 ./robot_launch.sh      # one-off override
if [ -z "$CKPT" ] && [ -f "$HERE/tasks/$TASK.yaml" ]; then
    CKPT=$(grep -E '^policy:' "$HERE/tasks/$TASK.yaml" | head -1 \
           | sed 's/^policy:[[:space:]]*//; s/[[:space:]]*#.*$//')
    [ "$CKPT" = "null" ] && CKPT=""
fi
CKPT="${CKPT#policies/}"; CKPT="${CKPT%.ckpt}"
if [ -z "$CKPT" ]; then
    echo "No checkpoint: set CKPT=... or put 'policy: <name>' in tasks/$TASK.yaml"
    exit 1
fi
if [ ! -f "$HERE/policies/$CKPT.ckpt" ]; then
    echo "policies/$CKPT.ckpt not found. Available:"; ls "$HERE/policies/" | sed 's/^/  /'
    exit 1
fi
echo "checkpoint: $CKPT"

DRY_RUN="${DRY_RUN:-1}"
DRY_RUN_FLAG=()
if [ "$DRY_RUN" != "0" ]; then
    DRY_RUN_FLAG=(--dry_run)
fi

# Match the training encoder's behaviour by default (crop/resize + gaussian noise).
# Set to 0 for deterministic inference; camera crop and masks stay enabled either way.
#   INFERENCE_AUGMENTATION=0 ./robot_launch.sh
export INFERENCE_AUGMENTATION="${INFERENCE_AUGMENTATION:-1}"

# Directory holding valid_area.png and gripper_seg_mask.png, as used by build_dataset.py.
MASK_DIR="${MASK_DIR:-$HERE/config/masks}"

# Task-specific binary gripper endpoints, in COMMANDED mm. Only used when the policy is
# binary (detected from the checkpoint). Jaws end up ~5 mm tighter than commanded.
#   GRIPPER_CLOSE_MM=78 GRIPPER_OPEN_MM=80 UMI_GRIPPER_CMD_MAX_MM=80 ./robot_launch.sh
# Binary thresholds are separate env vars read directly by the script:
#   UMI_GRIPPER_ACTION_THRESHOLD=0.2 ./robot_launch.sh
# tasks/<TASK>.yaml supplies gripper widths and thresholds; GRIPPER_*_MM override.
TASK_FLAGS=()
if [ -n "$TASK" ]; then
    TASK_FLAGS=(--task "$HERE/tasks/$TASK.yaml")
fi

# CPU_VIDEO=1 records with the CPU h264 encoder instead of hevc_nvenc. nvenc has been
# failing to get a CUDA context in the forked recorder process, and when it dies the
# camera goes down with it.
# SHOW_POLICY_IMG=1 opens a window with the exact 224x224 tensor fed to the policy,
# after crop, resize and masks -- use it to check the masks land on the gripper.
EXTRA_FLAGS=()
if [ "${CPU_VIDEO:-0}" != "0" ]; then
    EXTRA_FLAGS+=(--cpu_video)
fi
if [ "${SHOW_POLICY_IMG:-0}" != "0" ]; then
    EXTRA_FLAGS+=(--show_policy_img)
fi

GRIPPER_FLAGS=()
if [ -n "$GRIPPER_OPEN_MM" ]; then
    GRIPPER_FLAGS+=(--gripper_open_mm "$GRIPPER_OPEN_MM")
fi
if [ -n "$GRIPPER_CLOSE_MM" ]; then
    GRIPPER_FLAGS+=(--gripper_close_mm "$GRIPPER_CLOSE_MM")
fi

# Safety: --clamp_radius=0.70 (or UMI_CLAMP_RADIUS=0.70) caps the commanded FLANGE
# distance from the robot base in metres, keeping the arm off the full-extension
# elbow singularity that caused the ep-13/14 runaways in eval_rotate_box_umi_120.
# The flange, not the TCP, is what runs out of reach: ep 14 flailed with the TCP
# clamped at 0.68 because tool rotation swung the flange out to 0.78.
# Passed straight through via "$@" below, like any other eval_real_local.py flag.
#   DRY_RUN=0 TASK=sugar_box ./robot_launch.sh -f 5 -si 12 --clamp_radius=0.70

# -cc selects the policy's deterministic crop and the custom masks in MASK_DIR.
"$PY" "$HERE/eval_real_local.py" \
    --robot_config "$HERE/eval_robots_config.yaml" \
    -i "$HERE/policies/$CKPT.ckpt" \
    -o "$HERE/data/eval_$CKPT" \
    -cc --mask_dir "$MASK_DIR" \
    "${DRY_RUN_FLAG[@]}" \
    "${TASK_FLAGS[@]}" \
    "${GRIPPER_FLAGS[@]}" \
    "${EXTRA_FLAGS[@]}" \
    "$@"   # anything passed to robot_launch.sh goes straight through
