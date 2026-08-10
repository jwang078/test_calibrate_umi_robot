import torch

from diffusion_policy.model.vision.timm_obs_encoder import (
    TimmObsEncoder as BaseTimmObsEncoder,
)


class TimmObsEncoder(BaseTimmObsEncoder):
    """Upstream encoder with Gaussian noise and optional eval-time augmentation."""

    def __init__(self, *args, add_gaussian_blur=None, **kwargs):
        super().__init__(*args, **kwargs)
        self.add_gaussian_blur = add_gaussian_blur
        self.inference_augmentation = True

    def forward(self, obs_dict):
        features = []
        batch_size = next(iter(obs_dict.values())).shape[0]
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
