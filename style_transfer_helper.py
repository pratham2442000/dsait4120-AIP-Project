import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
import torchvision.models as models
import torchvision.transforms as transforms
import matplotlib.pyplot as plt
import os
from PIL import Image

def image_loader(path, img_width=128, img_height=128, device='cpu'):
    img = Image.open(path)
    img = transforms.Resize((img_width, img_height))(img)
    img = transforms.ToTensor()(img)
    img = img.unsqueeze(0)
    return img.to(device, torch.float)

def save_image(tensor, title=None, out_folder=None):
    assert out_folder is not None and title is not None
    plt.figure()
    img = tensor.cpu().clone()
    img = img.squeeze(0)
    img = transforms.ToPILImage()(img)
    plt.imshow(img)
    plt.axis('off')
    plt.title(title)

    fig_path = os.path.join(out_folder, f'{title}.png')
    plt.savefig(fig_path, bbox_inches='tight')

    plt.close()

class Vgg19(torch.nn.Module):
    def __init__(self, image_layers, device):
        super().__init__()
        vgg = models.vgg19(weights=models.VGG19_Weights.IMAGENET1K_V1).features.to(device).eval()
        self.slices = []
        self.layer_names = []
        self._remaining_layers = set(image_layers)
        self._conv_names = [
            'conv1_1', 'conv1_2',
            'conv2_1', 'conv2_2',
            'conv3_1', 'conv3_2', 'conv3_3', 'conv3_4',
            'conv4_1', 'conv4_2', 'conv4_3', 'conv4_4',
            'conv5_1', 'conv5_2', 'conv5_3', 'conv5_4',
        ]
        self.relu_names = [
            'relu1_1', 'relu1_2',
            'relu2_1', 'relu2_2',
            'relu3_1', 'relu3_2', 'relu3_3', 'relu3_4',
            'relu4_1', 'relu4_2', 'relu4_3', 'relu4_4',
            'relu5_1', 'relu5_2', 'relu5_3', 'relu5_4',
        ]

        i = 0
        i_relu = 0
        model = torch.nn.Sequential()
        for layer in vgg.children():
            new_slice = False
            if isinstance(layer, nn.Conv2d):
                name = self._conv_names[i]
                i += 1

                if name in image_layers:
                    new_slice = True
                    self.layer_names.append(name)
                    self._remaining_layers.remove(name)

            elif isinstance(layer, nn.ReLU):
                name = self.relu_names[i]
                layer = nn.ReLU(inplace=False)
                i_relu += 1

                if name in image_layers:
                    new_slice = True
                    self.layer_names.append(name)
                    self._remaining_layers.remove(name)

            elif isinstance(layer, nn.MaxPool2d):
                name = 'pool{}'.format(i)

            elif isinstance(layer, nn.BatchNorm2d):
                name = 'bn{}'.format(i)

            model.add_module(name, layer)

            if new_slice:
                self.slices.append(model)
                model = torch.nn.Sequential()

            if len(self._remaining_layers) < 1:
                break

        if len(self._remaining_layers) > 0:
            raise Exception('Not all layers provided in content_layes and/or style_layers exist.')

    def forward(self, x):
        outs = []
        for slice in self.slices:
            x = slice(x)
            outs.append(x.clone())

        out = dict(zip(self.layer_names, outs))
        return out

    def decoder(self):
        # Decoder taken from Huang, Zhang and Gao (2019)
        nn.Sequential(
            nn.ReflectionPad2d((1, 1, 1, 1)),
            nn.Conv2d(512, 256, (3, 3)),
            nn.ReLU(),
            nn.Upsample(scale_factor=2, mode='nearest'),
            nn.ReflectionPad2d((1, 1, 1, 1)),
            nn.Conv2d(256, 256, (3, 3)),
            nn.ReLU(),
            nn.ReflectionPad2d((1, 1, 1, 1)),
            nn.Conv2d(256, 256, (3, 3)),
            nn.ReLU(),
            nn.ReflectionPad2d((1, 1, 1, 1)),
            nn.Conv2d(256, 256, (3, 3)),
            nn.ReLU(),
            nn.ReflectionPad2d((1, 1, 1, 1)),
            nn.Conv2d(256, 128, (3, 3)),
            nn.ReLU(),
            nn.Upsample(scale_factor=2, mode='nearest'),
            nn.ReflectionPad2d((1, 1, 1, 1)),
            nn.Conv2d(128, 128, (3, 3)),
            nn.ReLU(),
            nn.ReflectionPad2d((1, 1, 1, 1)),
            nn.Conv2d(128, 64, (3, 3)),
            nn.ReLU(),
            nn.Upsample(scale_factor=2, mode='nearest'),
            nn.ReflectionPad2d((1, 1, 1, 1)),
            nn.Conv2d(64, 64, (3, 3)),
            nn.ReLU(),
            nn.ReflectionPad2d((1, 1, 1, 1)),
            nn.Conv2d(64, 3, (3, 3)),
        )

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

    def channel_wise_attention(self, x, channels, reduction_ratio=4):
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
            conv_1x1 = nn.Conv2d(in_channels=input_feature_dict[layer].shape[1], out_channels=32, kernel_size=1)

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