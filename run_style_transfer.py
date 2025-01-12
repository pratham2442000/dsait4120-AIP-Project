import os
from style_transfer_helper import *

# Choose what feature maps to extract for the content and style loss
# We use the Multi-Level Feature Fusion layers as mentioned by Huang, Zhang and Gao (2019) to encode the image features
mlff_layers = ['relu5_1', 'relu4_1', 'relu3_1']

device = 'cpu'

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

model = Vgg19(mlff_layers, device)

# Retrieve feature maps for content and style image
# We do not need to calculate gradients for these feature maps
with torch.no_grad():
    style_features = model(style_img)
    content_features = model(content_img)