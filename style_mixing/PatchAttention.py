from style_mixing_helper import channel_wise_normalization
import torch
import torch.nn as nn
import torch.nn.functional as F

class PatchAttention():
    """"
    Patch Attention Module as described in Huang, Zhang and Gao (2019)

    Performs patch attention taking into account the content features, style features and the pre-processed style features
    by the MultiLevelFeatureFusion module. Returns for each style image a
    """

    def __init__(self, unfolding_kernel_size=3):
        # As specified in Huang, Zhang and Gao (2019)
        self.layer_to_take = 'relu4_1'
        self.unfolding_kernel_size = unfolding_kernel_size

    def get_conv_1x1(self, input_feats, in_channels, out_channels=70):
        """"
        Obtains a 1 x 1 convolution of the input features.
        Input shape: [B, C_in, H, W]
        Output shape: [B, C_out, H, W]
        """
        conv_1x1 = nn.Conv2d(in_channels=in_channels, out_channels=out_channels, kernel_size=1, padding=0)

        return conv_1x1(input_feats)

    def pad_and_unfold(self, feats, is_style=False):
        """"
        Performs an unfolding operation on the input features.
        Input shape: [B, C, H, W]
        Output shape: [B, C * (unfolding_kernel_size**2), L] where L is the number of blocks that have been unfolded
        *Note:* if the style features are unfolded, they are also permuted to allow for matrix multiplication with the
        unfolded content features.
        """

        padding = self.unfolding_kernel_size // 2
        unfold = nn.Unfold(kernel_size=(self.unfolding_kernel_size, self.unfolding_kernel_size), dilation=1, padding=0)
        content_pad = nn.ReflectionPad2d(padding)

        feats = content_pad(feats)

        # permute the style features to allow matrix multiplication with the unfolded content features
        if not is_style:
            return unfold(feats).permute(0, 2, 1)
        else:
            return unfold(feats)

    def get_patch_attention_output(self, content_feats, style_feats, fused_style_feats):

        """"
        Applies patch attention which takes into account the content features, style features and fused style features.
        """

        content_layer_feat = channel_wise_normalization(content_feats[self.layer_to_take])
        style_layer_feats = [channel_wise_normalization(feat[self.layer_to_take]) for feat in style_feats]

        # Bring all style layer features to the same size as the content layer
        style_layer_feats = [F.interpolate(feats, size=(content_layer_feat.shape[2], content_layer_feat.shape[3]))
                             for feats in style_layer_feats]

        batches = content_layer_feat.shape[0]
        out_channels = 70

        # Get a 1x1 convolution of all features - bring them to the same channel size
        content_layer_feat = self.get_conv_1x1(content_layer_feat, content_layer_feat.shape[1], out_channels=out_channels)
        style_layer_feats = [self.get_conv_1x1(feats, feats.shape[1], out_channels=out_channels) for feats in style_layer_feats]
        style_layer_fused_feats = [self.get_conv_1x1(feats, feats.shape[1], out_channels=out_channels) for feats in fused_style_feats]

        # Unfold the content and style features
        vectorized_patches_content = self.pad_and_unfold(content_layer_feat)
        vectorized_patches_styles = [self.pad_and_unfold(feats, is_style=True) for feats in style_layer_feats]

        f_s_fused1 = []
        con_f_coresp = []

        for i in range(len(vectorized_patches_styles)):

            assert vectorized_patches_styles[i].shape[2] == vectorized_patches_content.shape[1]

            # Matrix multiplication of content and style features => correspondence score
            corresp_score = torch.matmul(vectorized_patches_styles[i], vectorized_patches_content)

            semantic_attention_map = F.softmax(corresp_score, dim=-1)

            assert semantic_attention_map.shape == corresp_score.shape

            # Element-wise multiplication
            con_f_coresp.append(corresp_score * semantic_attention_map)

            f_s_fused = style_layer_fused_feats[i].view(batches, -1, semantic_attention_map.shape[2])

            # Matric multiplication
            f_s_fused1.append(torch.matmul(f_s_fused, semantic_attention_map))


        return f_s_fused1, con_f_coresp

