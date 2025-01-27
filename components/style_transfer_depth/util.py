import numpy as np
from PIL import Image

def mask_image_depth(image1, depth, thresholds):
    image1 = np.asarray(image1)

    if len(depth.shape) > 2:
        raise ValueError("The depth map (image2) must be a single-channel image.")


    depth = (depth - np.min(depth)) / (np.max(depth) - np.min(depth))

    min_threshold, max_threshold = thresholds
    mask = (depth >= min_threshold) & (depth <= max_threshold)
    masked_image_array = np.copy(image1)
    masked_image_array[~mask] = 0

    return Image.fromarray(masked_image_array)


def create_bins(n):
    bin_edges = np.linspace(0, 1, n + 1)
    bins = [[bin_edges[i], bin_edges[i + 1]] for i in range(n)]
    return bins
