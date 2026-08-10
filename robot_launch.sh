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
# TASK=chili_can (or sugar_box) loads tasks/<name>.yaml for the gripper widths and
# thresholds measured for that object. GRIPPER_*_MM below still override it.
TASK="${TASK:-chili_can}"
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

# -cc selects the policy's deterministic crop and the custom masks in MASK_DIR.
"$PY" "$HERE/eval_real_local.py" \
    --robot_config "$HERE/eval_robots_config.yaml" \
    -i "$HERE/policies/chili_place_plate_umi_binary_30.ckpt" \
    -o "$HERE/data/eval_chili_place_plate_umi_binary_30" \
    -cc --mask_dir "$MASK_DIR" \
    "${DRY_RUN_FLAG[@]}" \
    "${TASK_FLAGS[@]}" \
    "${GRIPPER_FLAGS[@]}" \
    "${EXTRA_FLAGS[@]}" \
    "$@"   # anything passed to robot_launch.sh goes straight through
