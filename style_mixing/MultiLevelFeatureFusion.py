import torch
import torch.nn as nn
import torch.nn.functional as F

class MultiLevelFeatureFusion():
    """"
    Multi-level feature fusion as defined in Huang, Zhang and Gao (2019).
    Takes the input features from three layers of a VGG (relu5_1, relu4_1, relu3_1), processes the feature and outputs
    a single feature map containing the fused features of the three layers.
    """
    layers_to_fuse = None
    model = None

    def __init__(self):
        # Input layers as highlighted in Huang, Zhang and Gao (2019)
        self.layers_to_fuse = ['relu5_1', 'relu4_1', 'relu3_1']

    def channel_wise_attention(self, x, channels, reduction_ratio=2):
        # input shape: [B, C, H, W]
        pooled = nn.AdaptiveAvgPool2d(1)(x)
        pooled = pooled.view(pooled.size(0), -1)

        fc1 = nn.Linear(channels, channels // reduction_ratio, bias=False)
        fc2 = nn.Linear(channels // reduction_ratio, channels, bias=False)

        result = fc1(pooled)
        result = nn.ReLU(inplace=True)(result)
        result = fc2(result)
        result = nn.ReLU(inplace=True)(result)
        result = nn.Sigmoid()(result)

        # final shape: [B, C]
        return result

    def pad_and_convolve(self, input, kernel_size, input_channels, output_channels):

        """"
        pad the image when applying a convolution to maintain the image size
        """

        conv = nn.Conv2d(in_channels=input_channels, out_channels=output_channels, kernel_size=kernel_size, padding=kernel_size // 2)

        return conv(input)

    def get_fused_output(self, input_feature_dict):

        """"
            @param input_feature_dict: input dictionary with features per VGG19 layer
            @return fused features from the relu3_1, relu4_1 and relu5_1 layers
        """

        feats_per_layer = {}
        max_conv_size = [-1, -1]

        # Apply a 1 x 1 convolution to the extracted features from all layers
        for layer in self.layers_to_fuse:
            # Conv shape: [B, out_channels, feat_size, feat_size]
            feats_per_layer[layer] = self.pad_and_convolve(input_feature_dict[layer], 1, input_feature_dict[layer].shape[1], 70)

            if feats_per_layer[layer].shape[2] > max_conv_size[0]:
                max_conv_size[0] = feats_per_layer[layer].shape[2]
            if feats_per_layer[layer].shape[3] > max_conv_size[1]:
                max_conv_size[1] = feats_per_layer[layer].shape[3]

        resized_feats = []

        # Bring all features to the same size by interpolation
        for layer in self.layers_to_fuse:
            # Conv shape: [B, out_channels, max_feat_size, max_feat_size]
            resized_feats.append(F.interpolate(feats_per_layer[layer], size=(max_conv_size[0], max_conv_size[1])))

        # Concatenate features for all layers
        # shape: [B, out_channels * 3, max_feat_size, max_feat_size]
        feat_layer_concat = torch.cat(resized_feats, dim=1)

        # Apply channel wise attention to the feature concatenation
        feat_layer_processed = self.channel_wise_attention(feat_layer_concat, channels=feat_layer_concat.shape[1])
        feat_layer_processed = feat_layer_processed.view(feat_layer_processed.shape[0], feat_layer_processed.shape[1], 1, 1)

        # Apply a 3x3 convolution to the fused feats
        fused_feats = feat_layer_concat * feat_layer_processed
        print(fused_feats.shape)
        fused_feats = self.pad_and_convolve(fused_feats, 3, fused_feats.shape[1], 70)
        print(fused_feats.shape)

        # Element-wise multiplication of the processed features with the original features
        return fused_feats