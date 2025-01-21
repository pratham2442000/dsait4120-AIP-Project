import numpy as np
import torch
import matplotlib.pyplot as plt
import cv2
from PIL import Image, ImageDraw, ImageFont

from text.subnetworks.groundingdino_text_object_detector import GroundingDINOTextObjectDetector
from text.subnetworks.segment_anything_object_segmenter import SegmentAnythingObjectSegmenter

class FastTextStyleTransfer():
    def __init__(self, device):
        self.device = device

        self.text_object_detector = GroundingDINOTextObjectDetector()

        self.object_segmenter = SegmentAnythingObjectSegmenter()

    def perform_mask_extraction(self, image_path, text_prompt):
        pass