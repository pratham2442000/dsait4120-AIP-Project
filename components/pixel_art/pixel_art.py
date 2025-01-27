import cv2 as cv
import numpy as np
from PIL import Image
import json
from components.pixel_art.util import Hex_RGB


class Pixel_Art:
    def __init__(self, image, rescale_value,colour_palette):
        self.image = image
        self.rescale_value = rescale_value
        self.colour_palette = colour_palette


    def pixelate(self, pixel_size):
        self.image = cv.resize(self.image, (pixel_size, pixel_size), interpolation=cv.INTER_NEAREST)
        self.image = cv.resize(self.image, (256, 256), interpolation=cv.INTER_NEAREST)
        self.image = cv.cvtColor(self.image, cv.COLOR_BGR2RGB)
        return Image.fromarray(self.image)

