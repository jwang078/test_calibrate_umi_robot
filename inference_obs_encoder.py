import os

import numpy as np   # before cv2, same ordering rule as everywhere else
import cv2
import torch

from diffusion_policy.model.vision.timm_obs_encoder import (
    TimmObsEncoder as BaseTimmObsEncoder,
)

try:
    import debug_video   # same folder; saves final_im.mp4 next to the episode video
except ImportError:      # encoder stays usable outside the eval harness
    debug_video = None

# SHOW_FINAL_IM=1 opens a window with the tensor exactly as the ViT receives it:
# after RandomCrop + ColorJitter + the additive gaussian noise. This is the
# 'final_im' debug view Harry toggles by uncommenting lines in his
# timm_obs_encoder.py:274 -- the heavy rainbow speckle is correct and deliberate
# (the noise bridges the sim2real gap; SplatSim failed without it).
SHOW_FINAL_IM = os.environ.get('SHOW_FINAL_IM', '0') == '1'


class TimmObsEncoder(BaseTimmObsEncoder):
    """Upstream encoder with Gaussian noise and optional eval-time augmentation."""

    def __init__(self, *args, add_gaussian_blur=None, **kwargs):
        super().__init__(*args, **kwargs)
        self.add_gaussian_blur = add_gaussian_blur
        self.inference_augmentation = True

    def forward(self, obs_dict):
        features = []
        batch_size = next(iter(obs_dict.values())).shape[0]
        # NOTE: with inference_augmentation on (the default), this matches Harry's
        # encoder, which applies the transforms and noise unconditionally. Turning it
        # off deviates from how the policy was validated -- diagnostics only.
        augment = self.training or self.inference_augmentation

        for key in self.rgb_keys:
            img = obs_dict[key]
            batch, horizon = img.shape[:2]
            assert batch == batch_size
            assert img.shape[2:] == self.key_shape_map[key]
            img = img.reshape(batch * horizon, *img.shape[2:])
            if augment:
                img = self.key_transform_map[key](img)
                if self.add_gaussian_blur:
                    img = img + (
                        torch.randn_like(img)
                        * self.add_gaussian_blur
                        * torch.rand(1).item()
                    )

            if SHOW_FINAL_IM or debug_video is not None:
                # Harry's display conversion verbatim (comment-toggle replaced by the
                # env var). Deliberately NOT clipped before the uint8 cast: noise
                # pushing pixels out of [0,255] wraps around, which is what makes his
                # windows rainbow-speckled -- clip it and the same noise looks like
                # mild grey grain, inviting a wrong "our noise is weaker" conclusion.
                final_im = cv2.cvtColor(
                    (img[-1].permute(1, 2, 0).detach().cpu().numpy() * 255)
                    .astype(np.uint8), cv2.COLOR_BGR2RGB)
                if debug_video is not None:
                    # no-op unless an episode started a writer directory
                    debug_video.write('final_im', final_im)
                if SHOW_FINAL_IM:
                    cv2.imshow('final_im', final_im)
                    cv2.pollKey()

            feature = self.aggregate_feature(self.key_model_map[key](img))
            assert feature.shape[0] == batch * horizon
            features.append(feature.reshape(batch, -1))

        for key in self.low_dim_keys:
            data = obs_dict[key]
            batch, horizon = data.shape[:2]
            assert batch == batch_size
            assert data.shape[2:] == self.key_shape_map[key]
            features.append(data.reshape(batch, -1))

        return torch.cat(features, dim=-1)
