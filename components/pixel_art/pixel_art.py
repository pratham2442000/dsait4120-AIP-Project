import cv2
import numpy as np
from PIL import Image
from sklearn.neighbors import KDTree

class PixelArt:
    def __init__(self):
        self.colour_palette = None
        self.palette_tree = None

    def process(self, image, pixel_size=0.3, colour_palette=None, interpolate=False ,knn_smoothing=False, k_clusters=10):
        """Processes an image into pixel art.

        Args:
            image: Input image as a NumPy array or PIL Image.
            pixel_size: Scaling factor for pixelation (0.0-1.0).
            colour_palette: Color palette as a NumPy array (Nx3 RGB).
            interpolate: Whether to interpolate colors between palette entries.
            knn_smoothing: Whether to apply k-means clustering for smoothing.
            k_clusters: Number of clusters for k-means smoothing.

        Returns:
            Pixelated image as a PIL Image.
        """

        if not isinstance(image, np.ndarray):
            image = np.asarray(image)

        if colour_palette is not None:
            self.colour_palette = np.asarray(colour_palette.display_palette((1, 100), interpolate=interpolate)).reshape((-1, 3))
            self.palette_tree = KDTree(self.colour_palette, metric = "l2") # Build KDTree only once




        if self.colour_palette is not None:
            img = self._convert_palette(image)

        img = self._pixelate(img, pixel_size)

        if knn_smoothing:
            img = self._knn_smoothing(img, k_clusters)

        return Image.fromarray(img.astype(np.uint8))

    def _pixelate(self, image, pixel_size):
        """Pixelates the image using nearest-neighbor interpolation."""
        new_size = (int(image.shape[1] * pixel_size), int(image.shape[0] * pixel_size))
        small_img = cv2.resize(image, new_size, interpolation=cv2.INTER_NEAREST)
        return cv2.resize(small_img, (image.shape[1], image.shape[0]), interpolation=cv2.INTER_NEAREST)

    def _convert_palette(self, img):
        """Converts the image to the specified color palette using KDTree."""
        height, width, _ = img.shape
        img_reshaped = img.reshape((-1, 3))
        _, indices = self.palette_tree.query(img_reshaped)
        return self.colour_palette[indices].reshape((height, width, 3))

    def _knn_smoothing(self, img, k_clusters):
        """Applies k-means clustering for smoothing."""
        pixel_values = img.reshape((-1, 3)).astype(np.float32)

        # Use less iterations for speed, might need adjustment
        criteria = (cv2.TERM_CRITERIA_EPS + cv2.TERM_CRITERIA_MAX_ITER, 10, 1.0)
        _, labels, centers = cv2.kmeans(pixel_values, k_clusters, None, criteria, 10, cv2.KMEANS_RANDOM_CENTERS)
        centers = np.uint8(centers)
        return centers[labels.flatten()].reshape(img.shape)