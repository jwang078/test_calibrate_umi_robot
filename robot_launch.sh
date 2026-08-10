#!/bin/bash
# Local equivalent of demo_universal_manipulation_interface/robot_launch.sh, running
# eval_real_local.py (this folder) against chili_place_plate.ckpt.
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

# -cc corrects the anamorphic capture (fx/fy = 1.19) so the policy input is not
# horizontally stretched; the aspect is read from the fisheye json. Drop both flags to
# fall back to the upstream image path.
"$PY" "$HERE/eval_real_local.py" \
    --robot_config "$HERE/eval_robots_config.yaml" \
    -i "$HERE/policies/chili_place_plate.ckpt" \
    -o "$HERE/data/eval_chili_place_plate" \
    -cc --camera_intrinsics "$HERE/config/gopro_intrinsics_fisheye.json" \
    "${DRY_RUN_FLAG[@]}"
