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
        pooled = nn.AdaptiveAvgPool2d(1)(x)
        pooled = pooled.view(pooled.size(0), -1)

        fc1 = nn.Linear(channels, channels // reduction_ratio, bias=False)
        fc2 = nn.Linear(channels // reduction_ratio, channels, bias=False)

        result = fc1(pooled)
        result = nn.ReLU(inplace=True)(result)
        result = fc2(result)
        result = nn.ReLU(inplace=True)(result)
        result = nn.Sigmoid()(result)

        return result

    def get_fused_output(self, input_feature_dict):

        feats_per_layer = {}
        max_conv_size = -1

        # Apply a 1 x 1 convolution to the extracted features from all layers
        for layer in self.layers_to_fuse:
            conv_1x1 = nn.Conv2d(in_channels=input_feature_dict[layer].shape[1], out_channels=70, kernel_size=1)

            feats_per_layer[layer] = conv_1x1(input_feature_dict[layer])

            if feats_per_layer[layer].shape[2] > max_conv_size:
                max_conv_size = feats_per_layer[layer].shape[2]

        resized_feats = []

        # Bring all features to the same size by interpolation
        for layer in self.layers_to_fuse:
            if feats_per_layer[layer].shape[2] < max_conv_size:
                resized_feats.append(F.interpolate(feats_per_layer[layer], size=max_conv_size))
            else:
                resized_feats.append(feats_per_layer[layer])

        # Concatenate features for all layers
        feat_layer_concat = torch.cat(resized_feats, dim=1)

        # Apply channel wise attention to the feature concatenation
        feat_layer_processed = self.channel_wise_attention(feat_layer_concat, channels=feat_layer_concat.shape[1])
        feat_layer_processed = feat_layer_processed.view(feat_layer_processed.shape[0], feat_layer_processed.shape[1], 1, 1)

        # Element-wise multiplication of the processed features with the original features
        return feat_layer_concat * feat_layer_processed