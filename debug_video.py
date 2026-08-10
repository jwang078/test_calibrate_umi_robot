"""Per-episode debug video writers.

Saves the two debug views next to the episode's camera recording, so
videos/<episode>/ holds:

    0.mp4             raw camera (written by the env, 60 fps)
    policy_input.avi  the obs tensor handed to predict_action (clean, masked, 224x224)
    final_im.avi      the tensor as the ViT receives it (crop + jitter + gaussian
                      noise), matching Harry's 'final_im' debug window

Writers are frame-size-lazy and only active between start() and close(); write() is a
no-op otherwise, so callers never need to know whether an episode is recording.
Frames arrive once per inference (~frequency/steps_per_inference Hz), which is the fps
these are encoded at -- playback is roughly wall-clock.
"""
import atexit
import os

import numpy as np   # before cv2, same ordering rule as everywhere else
import cv2

_dir = None
_fps = 2.0
_writers = {}


def start(directory, fps):
    """Begin an episode: subsequent write() calls create/append <name>.mp4 here."""
    global _dir, _fps
    close()
    os.makedirs(directory, exist_ok=True)
    _dir = directory
    _fps = max(0.5, float(fps))


def write(name, frame_bgr):
    """Append one BGR uint8 frame to <dir>/<name>.avi. No-op when not started."""
    if _dir is None or frame_bgr is None:
        return
    frame_bgr = np.ascontiguousarray(frame_bgr)
    w = _writers.get(name)
    if w is None:
        # MJPG (intra-only): every frame is coded independently, so the per-frame
        # gaussian noise cannot produce inter-frame compression artifacts -- mp4v's
        # motion compensation has nothing to match between noise fields and rendered
        # it as blocky flicker on top of the real noise pulsing.
        path = os.path.join(_dir, f'{name}.avi')
        h, ww = frame_bgr.shape[:2]
        w = cv2.VideoWriter(path, cv2.VideoWriter_fourcc(*'MJPG'), _fps, (ww, h))
        if w.isOpened():
            w.set(cv2.VIDEOWRITER_PROP_QUALITY, 97)
        if not w.isOpened():
            print(f'[debug_video] could not open {path}; disabling this writer')
            _writers[name] = False
            return
        _writers[name] = w
        print(f'[debug_video] recording {path} at {_fps:.2f} fps')
    if w is False:
        return
    if frame_bgr.dtype != np.uint8:
        frame_bgr = frame_bgr.astype(np.uint8)
    w.write(frame_bgr)


def close():
    """End the episode: flush and release all writers."""
    global _dir
    for w in _writers.values():
        if w is not False:
            w.release()
    _writers.clear()
    _dir = None


atexit.register(close)
