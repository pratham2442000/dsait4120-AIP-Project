import copy
import numpy as np
import torch
import torch.nn as nn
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

def channel_wise_normalization(img):
    """
    Channel-wise normalization. Takes a tensor of shape [B, C, H, W] containing image features and
    normalizes it per channel.
    """

    mean = img.mean(dim=1, keepdim=True)
    std = img.std(dim=1, keepdim=True)

    return (img - mean) / std

def seed_everything(seed):
    np.random.seed(seed)
    torch.manual_seed(seed)

class Vgg19(torch.nn.Module):
    def __init__(self, image_layers, is_decoder=False, device):
        super().__init__()
        vgg = models.vgg19(weights=models.VGG19_Weights.IMAGENET1K_V1).features.to(device).eval()
        self.slices_encoder = []
        self.slices_decoder = []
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
        layers_enc = []
        layers_dec = []
        for layer in vgg.children():
            new_slice = False

            layer_cpy = copy.deepcopy(layer)

            if isinstance(layer, nn.ReLU):
                name = self.relu_names[i]
                i += 1

                if name in image_layers:
                    new_slice = True
                    self.layer_names.append(name)
                    self._remaining_layers.remove(name)

                layer_cpy._name = name

                layers_enc.append(layer_cpy)
                layers_dec.append(layer_cpy)

            elif isinstance(layer, nn.Conv2d):
                # Append this layer for
                name = 'conv{}'.format(i)

                layers_enc.append(layer)

                layers_dec.append(nn.ConvTranspose2d(in_channels=layer.out_channels, out_channels=layer.in_channels,
                                              kernel_size=layer.kernel_size, stride=layer.stride, padding=layer.padding))

                layer_cpy._name = name

                layers_enc.append(layer_cpy)
                layers_dec.append(layer_cpy)


            elif isinstance(layer, nn.MaxPool2d):
                name = 'pool{}'.format(i)

                layer_cpy._name = name

                layers_enc.append(layer_cpy)
                layers_dec.append(layer_cpy)

            elif isinstance(layer, nn.BatchNorm2d):
                name = 'bn{}'.format(i)

                layer_cpy._name = name

                layers_enc.append(layer_cpy)
                layers_dec.append(layer_cpy)

            if new_slice:
                self.slices_encoder.append(torch.nn.Sequential(*layers_enc))
                self.slices_decoder.append(torch.nn.Sequential(layers_dec.reverse()))

                layers_enc = []
                layers_dec = []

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

    def decoder(self, channels):
        # Inspired by decoder from Huang, Zhang and Gao (2019)
        return nn.Sequential(
            nn.ReflectionPad2d((1, 1, 1, 1)),
            nn.Conv2d(channels, channels // 8, (3, 3)),
            nn.ReLU(),
            # nn.ReflectionPad2d((1, 1, 1, 1)),
            # nn.Conv2d(channels // 2, channels // 4, (3, 3)),
            # nn.ReLU(),
            # nn.ReflectionPad2d((1, 1, 1, 1)),
            # nn.Conv2d(channels // 4, channels // 8, (3, 3)),
            # nn.ReLU(),
            nn.ReflectionPad2d((1, 1, 1, 1)),
            nn.Conv2d(channels // 8, 3, (3, 3)),
        )