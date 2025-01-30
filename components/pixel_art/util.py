import numpy as np
import cv2

def hex_to_rgb(hex_color):
    """Converts a hex color string to an RGB tuple."""
    hex_color = hex_color.lstrip("#")
    return tuple(int(hex_color[i:i+2], 16) for i in (0, 2, 4))

def knn_smoothing(img, k_clusters):
    """Applies k-means clustering for smoothing."""
    pixel_values = img.reshape((-1, 3)).astype(np.float32)

    # Use less iterations for speed, might need adjustment
    criteria = (cv2.TERM_CRITERIA_EPS + cv2.TERM_CRITERIA_MAX_ITER, 10, 1.0)
    _, labels, centers = cv2.kmeans(pixel_values, k_clusters, None, criteria, 10, cv2.KMEANS_RANDOM_CENTERS)
    centers = np.uint8(centers)
    return centers[labels.flatten()].reshape(img.shape)

def edge_detection(img, edge_threshold):
    """Performs edge detection using the Canny algorithm."""
    edge_threshold = re_map(edge_threshold, 0, 100, 300, 1)
    gray = cv2.cvtColor(img, cv2.COLOR_RGB2GRAY)
    edges = cv2.Canny(gray, edge_threshold, edge_threshold * 2)
    return edges

def overlay_edges(img, edges):
    """Overlays the detected edges onto the original image."""
    edge_color = np.array([0, 0, 0])  # Black edges
    img = np.where(edges[..., None] > 0, edge_color, img)  # Ensure correct broadcasting
    return img

def re_map(value, old_min, old_max, new_min, new_max):
    """Remaps a value from one range to another."""
    re = (value - old_min) * (new_max - new_min) / (old_max - old_min) + new_min

    if re > new_min:
        return new_min
    elif re < new_max:
        return new_max
    else:
        return re
