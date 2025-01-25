from typing import List
from torch import Tensor, stack


class StyleMixer():
    def __init__(self, style_feat_list:List[Tensor], style_feat_weights:List[int]):
        """"
        Fuses multiple style images in order to obtain a style-mixed output.
        @param style_feat_list: Contains all style image features to fuse. The image features are stored in a tensor of
            shape [B, C, H, W]
        @param style_feat_weights: List of weights for each style image. Images with a higher weight will have a higher
        style contribution to the final style.
        """

        self.style_feat_list = style_feat_list

        # Ensure that the weights sum to 1
        self.style_feat_weights = self.min_max_scaling(style_feat_weights)

    def mix(self):
        # Compute channel-wise means and standard deviations
        means = [x.mean(dim=(2, 3)) for x in self.style_feat_list]
        stds = [x.std(dim=(2, 3)) for x in self.style_feat_list]

        zip_means = zip(means, self.style_feat_weights)
        zip_stds = zip(stds, self.style_feat_weights)

        gamma_mix = stack([x * weight for x, weight in zip_stds])
        beta_mix = stack([x * weight for x, weight in zip_means])

        return gamma_mix * (self.style_feat_list[0] - means[0]) / stds[0] + beta_mix

    def min_max_scaling(self, x):
        return (x - x.min()) / (x.max() - x.min())
