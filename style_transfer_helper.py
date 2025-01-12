import numpy as np
import torch
import torch.nn as nn
import torchvision.models as models
import torchvision.transforms as transforms
import matplotlib.pyplot as plt
import os
from PIL import Image

# Choose what feature maps to extract for the content and style loss
# We use the ones as mentioned in Gatys et al. 2016
image_layers = ['conv1_1', 'conv2_1', 'conv3_1', 'conv4_1', 'conv4_2', 'conv5_1']

# Multi-Level Feature Fusion layers as mentioned by Huang, Zhang and Gao (2019)
mlff_layers = ['relu5_1', 'relu4_1', 'relu3_1']

device = 'cpu'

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

        i = 0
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
                name = 'relu{}'.format(i)
                layer = nn.ReLU(inplace=False)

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


content_img_name = 'woman.jpg'
style_img_name = 'starry_night.jpg'

# Paths
out_folder = 'outputs'
style_img_path = os.path.join('data/style_imgs', style_img_name)
content_img_path = os.path.join('data/content_imgs', content_img_name)
os.makedirs(out_folder, exist_ok=True)

# Load style and content images as tensors
# The shape of the images will be: [B, C, W, H]
style_img = image_loader(style_img_path, device=device, img_width=162, img_height=128)
content_img = image_loader(content_img_path, device=device, img_width=128, img_height=128)