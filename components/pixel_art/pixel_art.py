import cv2
import numpy as np
from PIL import Image
from sklearn.neighbors import KDTree
from components.pixel_art.util import knn_smoothing, edge_detection, overlay_edges

class PixelArt:
    def __init__(self):
        self.colour_palette = None
        self.palette_tree = None

    def process(self, image, pixel_size=0.3, colour_palette=None, interpolate=False, edge_detect=False, edge_threshold=50):
        """Processes an image into pixel art with optional edge detection.

        Args:
            image: Input image as a NumPy array or PIL Image.
            pixel_size: Scaling factor for pixelation (0.0-1.0).
            colour_palette: Color palette as a NumPy array (Nx3 RGB).
            interpolate: Whether to interpolate colors between palette entries.
            edge_detect: Whether to overlay edges on the final image.
            edge_threshold: Threshold value for edge detection mask.

        Returns:
            Pixelated image with optional edge overlay as a PIL Image.
        """

        if not isinstance(image, np.ndarray):
            image = np.asarray(image)

        if colour_palette is not None:
            self.colour_palette = np.asarray(colour_palette.display_palette((1, 256), interpolate=interpolate)).reshape(
                (-1, 3))
            self.palette_tree = KDTree(self.colour_palette, metric="l2")  # Build KDTree only once per process call, makes it faster

        img = image.copy()
        if self.colour_palette is not None:
            img = self._convert_palette(image)


        if pixel_size <= 0:
            pixel_size = 0.0001
        img, small_img = self._pixelate(img, pixel_size)

        if edge_detect:
            edges = edge_detection(small_img, edge_threshold)
            edges = cv2.resize(edges, (image.shape[1], image.shape[0]), interpolation=cv2.INTER_NEAREST)
            img = overlay_edges(img, edges)


        return Image.fromarray(img.astype(np.uint8))

    def _pixelate(self, image, pixel_size):
        """Pixelates the image using nearest-neighbor interpolation."""
        new_size = (int(image.shape[1] * pixel_size), int(image.shape[0] * pixel_size))
        small_img = cv2.resize(image, new_size, interpolation=cv2.INTER_NEAREST)
        return cv2.resize(small_img, (image.shape[1], image.shape[0]), interpolation=cv2.INTER_NEAREST), small_img

    def _convert_palette(self, img):
        """Converts the image to the specified color palette using KDTree."""
        height, width, _ = img.shape
        img_reshaped = img.reshape((-1, 3))
        _, indices = self.palette_tree.query(img_reshaped)
        return self.colour_palette[indices].reshape((height, width, 3))

