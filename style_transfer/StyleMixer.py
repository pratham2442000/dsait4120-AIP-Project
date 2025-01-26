from typing import List
from torch import Tensor, cat
from random import randrange

def min_max_scaling(list):
    return [(x - min(list)) / (max(list) - min(list)) for x in list]

def channel_norm(tensor, mean, std):
    return (tensor - mean.unsqueeze(2).unsqueeze(2)) / std.unsqueeze(2).unsqueeze(2)


class StyleMixer():
    def __init__(self, style_feat_list:List[Tensor], style_feat_weights:List[float]):
        """"
        Fuses multiple style images in order to obtain a style-mixed output.
        @param style_feat_list: Contains all style image features to fuse. The image features are stored in a tensor of
            shape [B, C, H, W]
        @param style_feat_weights: List of weights for each style image. Images with a higher weight will have a higher
        style contribution to the final style.
        """

        self.style_feat_list = style_feat_list

        # Ensure that the weights sum to 1
        if sum(style_feat_weights) != 1:
            self.style_feat_weights = min_max_scaling(style_feat_weights)
        else:
            self.style_feat_weights = style_feat_weights

        assert sum(style_feat_weights) == 1

    def mix(self):
        # Compute channel-wise means and standard deviations
        means = [x.mean(dim=(2, 3)) for x in self.style_feat_list]
        stds = [x.std(dim=(2, 3)) for x in self.style_feat_list]

        # Normalize all style features
        normalized_feats = []
        for i in range(len(self.style_feat_list)):
            normalized_feats.append(channel_norm(self.style_feat_list[i], means[i], stds[i]))

        # Take a random style feature into account every run
        # index = randrange(len(self.style_feat_list))
        index = self.style_feat_weights.index(max(self.style_feat_weights))

        gamma_mix = cat([x * weight for x, weight in zip(stds, self.style_feat_weights)], dim=0)
        beta_mix = cat([x * weight for x, weight in zip(means, self.style_feat_weights)], dim=0)

        final_mean = means[index].unsqueeze(2).unsqueeze(2)
        final_std = stds[index].unsqueeze(2).unsqueeze(2)

        # Mix all given styles into a single feature matrix
        # Result size: [1, C, H, W]
        diff = normalized_feats[index] - final_mean
        mult = gamma_mix.unsqueeze(2).unsqueeze(2) * diff
        mixed_style = mult / final_std + beta_mix.unsqueeze(2).unsqueeze(2)
        return mixed_style.mean(dim=0, keepdim=True)
