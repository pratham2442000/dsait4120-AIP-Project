from transformers import pipeline
import numpy as np
from PIL import Image
from util import mask_image_depth, create_bins


class DepthStyle:
    """
    A class that performs depth-guided style transfer using a depth estimation model and a style transfer model.
    """

    def __init__(self):
        """
        Initializes the DepthStyle class by loading the necessary models.
        """
        self.depth_pipeline = pipeline(task="depth-estimation", model="depth-anything/Depth-Anything-V2-Small-hf")
        self.style_pipeline = pipeline(task="image-to-image", model="flax-community/gluon2flax-style-transfer")

    def get_depth_map(self, image):
        """
        Computes the depth map for a given image.

        Args:
            image (PIL.Image or np.array): The input image.

        Returns:
            np.array: Depth map of the input image.
        """
        depth = self.depth_pipeline(image)["depth"]
        return np.asarray(depth)

    def apply_style_transfer(self, image, style):
        """
        Applies style transfer to an image.

        Args:
            image (PIL.Image or np.array): The input image.
            style (str): The style name.

        Returns:
            PIL.Image: The stylized image.
        """
        stylized_image = self.style_pipeline(image, style)[0]["image"]
        return stylized_image

    def generate_mip_layers(self, image, depth, n):
        """
        Generates masked images based on depth bins.

        Args:
            image (PIL.Image or np.array): The input image.
            depth (np.array): The depth map.
            n (int): The number of depth bins.

        Returns:
            list: List of masked images corresponding to depth bins.
        """
        bins = create_bins(n)
        return [mask_image_depth(image, depth, b) for b in bins]

    def process_mip_layers(self, masked_images, style):
        """
        Applies style transfer to each masked image.

        Args:
            masked_images (list): List of depth-masked images.
            style (str): The style to apply.

        Returns:
            list: List of stylized images.
        """
        return [self.apply_style_transfer(img, style) for img in masked_images]

    def reconstruct_mip_image(self, stylized_images, depth, n):
        """
        Reconstructs the final depth-stylized image using depth masks.

        Args:
            stylized_images (list): List of stylized images.
            depth (np.array): The depth map.
            n (int): The number of depth bins.

        Returns:
            PIL.Image: The final depth-aware stylized image.
        """
        bins = create_bins(n)
        final_images = [mask_image_depth(stylized_images[i], depth, bins[i]) for i in range(n)]
        mip = np.zeros((stylized_images[0].size[1], stylized_images[0].size[0], 3), dtype=np.uint8)
        for img in final_images:
            mip += np.asarray(img)
        return Image.fromarray(mip)

    def style_MIP(self, image, style, n):
        """
        Performs depth-guided style transfer using multiple depth layers.

        Args:
            image (PIL.Image or np.array): The input image.
            style (str): The style name.
            n (int): The number of depth layers.

        Returns:
            tuple: (final stylized image, list of stylized depth-layered images, list of masked depth images)
        """
        depth = self.get_depth_map(image)
        masked_images = self.generate_mip_layers(image, depth, n)
        stylized_images = self.process_mip_layers(masked_images, style)
        final_image = self.reconstruct_mip_image(stylized_images, depth, n)
        return final_image, stylized_images, masked_images
