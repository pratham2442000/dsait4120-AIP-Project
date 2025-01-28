import torch
import numpy as np
from PIL import Image
import torchvision.transforms as transforms
import torch.nn.functional as F
import os

class ColorPaletteTransfer():
    """"
    Applies the color palette of one image to another image. It is important to note that the two
    images should be compatible and depending on the source and target images the results may differ.
    Implementation taken from Reinhard et al. (2001)
    """

    def __init__(self):
        self.rgb_to_lms_matrix = torch.FloatTensor([[0.3811, 0.5783, 0.0402],
                                                    [0.1967, 0.7244, 0.0782],
                                                    [0.0241, 0.1288, 0.8444]])
        self.lms_to_ruderman1 = torch.FloatTensor([[1, 1, 1],
                                                   [1, 1, -2],
                                                   [1, -1, 0]])
        self.lms_to_ruderman2 = torch.FloatTensor([[1/np.sqrt(3), 0, 0],
                                                   [0, 1/np.sqrt(6), 0],
                                                   [0, 0, 1/np.sqrt(2)]])
        self.lms_to_rgb_matrix = torch.FloatTensor([[4.4679, -3.5873, 0.1193],
                                                    [-1.2186, 2.3809, -0.1624],
                                                    [0.0497, -0.2439, 1.2045]])

    def color_transfer_pipeline(self, source_img_filepath, target_img_filepath):
        # Source is the source of the color
        # Target is the photo on which to apply the color palette
        source_img = transforms.ToTensor()(Image.open(source_img_filepath))
        target_img = transforms.ToTensor()(Image.open(target_img_filepath))

        # Force source shape to be the same as destination shape via interpolation
        source_img = F.interpolate(source_img.unsqueeze(0), size=target_img.shape[1:], mode='bilinear',
                                   align_corners=True).squeeze(0)

        source_2d, source_shape = self.to_2d(source_img)
        target_2d, target_shape = self.to_2d(target_img)

        output = self.color_transfer(source_2d, target_2d)

        output_3d = self.to_3d(output, source_shape)

        return transforms.ToPILImage()(output_3d)


    def color_transfer(self, source_img, target_img):

        # Convert to Ruderman color space
        source_ruderman = self.rgb_to_ruderman(source_img)
        target_ruderman = self.rgb_to_ruderman(target_img)

        source_stds = source_ruderman.std(dim=0, keepdim=True)
        target_stds = target_ruderman.std(dim=0, keepdim=True)

        # Scale the data points from ONLY THE SOURCE IMAGE
        source_ruderman = source_ruderman - source_ruderman.mean(dim=0, keepdim=True)
        final_source = (target_stds / source_stds) * source_ruderman

        final_img = final_source + target_ruderman.mean(dim=0, keepdim=True)

        # Convert the two back to RGB
        final_img = self.ruderman_to_rgb(final_img)

        return final_img


    def rgb_to_ruderman(self, img:torch.Tensor):
        """"
        Convert an image from the RGB color space to the Ruderman color space.
        @param img an RGB image tensor. The image is arranged as [R, G, B], where the red green and blue values are three
        vectors repr. a 1d view of the image
        @return an image in the Ruderman color space.
        """
        # Convert to LMS color space
        lms = self.rgb_to_lms_matrix @ img

        # Eliminate skew by taking the logarithm per (L, M, S) channel
        lms_log = torch.log(torch.clamp(lms, min=1e-6))

        # Convert to Ruderman color space
        transform_matrix = self.lms_to_ruderman2 @ self.lms_to_ruderman1
        ruderman = transform_matrix @ lms_log

        return ruderman

    def ruderman_to_rgb(self, img:torch.Tensor):
        """"
        Convert an image from the Ruderman color space to the RGB color space.
        @param img an image tensor in the Ruderman space
        @return an RGB image. The image will be arranged as [R, G, B], where the red green and blue values are three
        vectors repr. a 1d view of the image
        """

        # Invert the rgb to lms transformation
        inverse_transform = (self.lms_to_ruderman2 @ self.lms_to_ruderman1).inverse()
        lms = inverse_transform @ img

        # Raise to the power of 10 to go back to linear space
        lms_linear = torch.exp(lms)

        # Convert from LMS to RGB
        rgb = self.lms_to_rgb_matrix @ lms_linear

        return rgb

    def to_2d(self, img):
        """"
        Takes an image as a tensor of shape [C, H, W] and transforms it into a tensor of shape [3, H * W]
        """
        result = img.view(3, -1)
        return result, img.shape

    def to_3d(self, img, new_shape):
        """"
        Takes an image as a tensor of shape [C, H * W] and transforms it into a tensor of shape [C, H, W]
        """
        return img.view(new_shape)

color_palette = ColorPaletteTransfer()

target_img_path = '../data/content_imgs/color_palette_target.png'
source_img_path = '../data/content_imgs/color_palette_target.png'

output = color_palette.color_transfer_pipeline(source_img_path, target_img_path)
output.save('out.png')