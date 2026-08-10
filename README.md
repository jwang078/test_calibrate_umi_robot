test gripper open and close and connection
```
python test_gripper.py
```

test the camera intrinsics from intrinsics.py
```
python undistort.py -c config/gopro_intrinsics_fisheye.json -i data/intrinsics/images
```





record extrinsic.py
```
python extrinsics.py -o extrinsics_output
```

Step 1 — capture (this is all extrinsics.py does):


conda activate umi
python extrinsics.py -o extrinsics_output
Freedrive the arm to a pose where the board is visible, press ENTER to capture, repeat, type x to finish. Writes images/, poses.json, joints.txt.

Step 2 — derive the extrinsics:


python calibrate_handeye.py -i extrinsics_output -ij config/gopro_intrinsics_fisheye.json
Board defaults are now 8×6 / 0.035 m, so no flags needed. Writes extrinsics_output/handeye.json.