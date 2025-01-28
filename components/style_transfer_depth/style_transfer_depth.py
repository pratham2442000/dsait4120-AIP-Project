# Description: This file contains the implementation of the style transfer that uses depth as guidance."""
"""
Look at multiple style transfer that use depth as guidance.

paper
    1) https://arxiv.org/pdf/1906.01123
    2) https://feedforward.github.io/blog/depth-aware/

"""

from transformers import pipeline
import matplotlib.pyplot as plt
import numpy as np
from PIL import Image
from util import mask_image_depth, create_bins

def depth_one(image):
    pipe = pipeline(task="depth-estimation", model="depth-anything/Depth-Anything-V2-Small-hf")
    depth = pipe(image)["depth"]
    return depth

def style_transfer(image, style):
    pipe = pipeline(task="image-to-image", model="flax-community/gluon2flax-style-transfer")
    stylized_image = pipe(image, style)[0]["image"]
    return stylized_image

def style_MIP(image, style, n):
    bins = create_bins(n)
    masked_images = []
    depth = depth_one(image)
    depth = np.asarray(depth)

    for i in range(n):
        masked_image = mask_image_depth(image, depth, bins[i])
        masked_images.append(masked_image)

    stylized_images = []
    for masked_image in masked_images:
        stylized_image = style_transfer(masked_image, style)
        stylized_images.append(stylized_image)

    final_images = []
    for i in range(n):
        final_image = mask_image_depth(stylized_images[i], depth, bins[i])
        final_images.append(final_image)

    for i in range(n):
        final_images[i].save(f"output/masked_image_{i}.png")

    mip = np.zeros((image.size[1], image.size[0], 3), dtype=np.uint8)
    for i in range(n):
        mip += np.asarray(final_images[i])

    mip = Image.fromarray(mip)

    return mip, final_images, masked_images


