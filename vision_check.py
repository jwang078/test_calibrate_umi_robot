"""Does the policy's output actually depend on the image?

Feeds the checkpoint identical proprioception with different camera frames -- real
frames with the can in different spots, a horizontally mirrored frame (can on the
opposite side), and a blank frame -- and compares the resulting action chunks.

If the mean chunk direction barely changes across conditions, the policy is executing
a learned motion prior and largely ignoring vision, which would explain "it always
goes left no matter where the can is".

Usage:
    python vision_check.py                       # uses episodes 22 and 36 by default
    python vision_check.py --frames a.png b.png  # or explicit images (1920x1080)
"""
import argparse
import os
import sys

import numpy as np   # before cv2, same ordering rule as everywhere else

sys.path.insert(0, '/home/amiga-bak/jennyw2/universal_manipulation_interface')
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

import cv2
import torch
import dill
import hydra

HERE = os.path.dirname(os.path.abspath(__file__))
DEFAULT_CKPT = 'chili_place_plate_umi_binary_120'
VIDEOS = os.path.join(HERE, 'data', 'eval_chili_place_plate_umi_binary_30', 'videos')


def frame_from_episode(ep, t_sec=1.5):
    path = os.path.join(VIDEOS, str(ep), '0.mp4')
    cap = cv2.VideoCapture(path)
    cap.set(cv2.CAP_PROP_POS_MSEC, t_sec * 1000)
    ok, f = cap.read()
    cap.release()
    assert ok, f'could not read {path}'
    return f


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--frames', nargs='*', default=None,
                    help='explicit 1920x1080 frames instead of episode videos')
    ap.add_argument('--episodes', nargs='*', type=int, default=[22, 36])
    ap.add_argument('--samples', type=int, default=8)
    ap.add_argument('--ckpt', default=DEFAULT_CKPT,
                    help='checkpoint name (no .ckpt) under policies/')
    args = ap.parse_args()

    import importlib.util
    spec = importlib.util.spec_from_file_location(
        'evl', os.path.join(HERE, 'eval_real_local.py'))
    evl = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(evl)

    os.chdir('/home/amiga-bak/jennyw2/universal_manipulation_interface')
    ckpt_path = os.path.join(HERE, 'policies', args.ckpt + '.ckpt')
    print(f'checkpoint: {args.ckpt}')
    pl = torch.load(open(ckpt_path, 'rb'), map_location='cpu', pickle_module=dill)
    cfg = pl['cfg']
    cfg.policy.obs_encoder._target_ = 'inference_obs_encoder.TimmObsEncoder'
    ws = hydra.utils.get_class(cfg._target_)(cfg)
    ws.load_payload(pl, exclude_keys=None, include_keys=None)
    policy = ws.ema_model if cfg.training.use_ema else ws.model
    policy.eval()
    policy.num_inference_steps = 16
    # deterministic comparison: no eval-time crop jitter / color jitter / noise
    policy.obs_encoder.inference_augmentation = False
    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    policy.to(device)

    conv = evl.PolicyImageConverter(
        out_size=(224, 224), mask_dir=os.path.join(HERE, 'config', 'masks'))

    conditions = {}
    if args.frames:
        for f in args.frames:
            conditions[os.path.basename(f)] = cv2.imread(f)
    else:
        for ep in args.episodes:
            conditions[f'ep{ep} frame'] = frame_from_episode(ep)
    first = next(iter(conditions.values()))
    conditions['mirrored'] = first[:, ::-1].copy()   # can on the opposite side
    conditions['blank gray'] = np.full_like(first, 110)

    # identical static proprio for every condition: relative obs of a non-moving arm
    proprio = {
        'robot0_eef_pos': torch.zeros(1, 2, 3),
        'robot0_eef_rot_axis_angle': torch.tensor(
            [[[1., 0., 0., 0., 1., 0.]] * 2]),   # identity rotation_6d
        'robot0_gripper_closed': torch.zeros(1, 2, 1),
    }

    print(f'{args.samples} samples per condition, augmentation OFF, device={device}\n')
    results = {}
    for name, frame in conditions.items():
        rgb = conv.forward(frame)[..., ::-1].astype(np.float32) / 255.0
        t = torch.from_numpy(np.moveaxis(rgb, -1, 0).copy()).float()
        obs = dict(proprio)
        obs['camera0_rgb'] = t[None, None].repeat(1, 2, 1, 1, 1)
        obs = {k: v.to(device) for k, v in obs.items()}
        nets = []
        grips = []
        for s in range(args.samples):
            torch.manual_seed(s)          # same noise seeds across conditions
            with torch.no_grad():
                a = policy.predict_action(obs)['action_pred'][0].cpu().numpy()
            nets.append(a[-1, :3] - a[0, :3])   # net relative displacement of chunk
            grips.append(a[:, 9].mean())
        nets = np.array(nets)
        m = nets.mean(axis=0)
        results[name] = m
        print(f'{name:14s} net rel-motion mean [{m[0]:+.4f} {m[1]:+.4f} {m[2]:+.4f}] '
              f'(spread {nets.std(axis=0).mean():.4f}) | gripper {np.mean(grips):+.2f}')

    names = list(results)
    base = results[names[0]]
    print('\ndeviation from first condition (same seeds, so differences = vision):')
    for n in names[1:]:
        d = results[n] - base
        print(f'  {n:14s} delta [{d[0]:+.4f} {d[1]:+.4f} {d[2]:+.4f}] '
              f'|delta| {np.linalg.norm(d):.4f} vs |base| {np.linalg.norm(base):.4f}')


if __name__ == '__main__':
    main()
