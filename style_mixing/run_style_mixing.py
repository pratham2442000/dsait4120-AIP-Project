import os
from style_mixing_helper import *
from MultiLevelFeatureFusion import *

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
style_imgs = [image_loader(style_img_path, device=device, img_width=162, img_height=128)]
content_img = image_loader(content_img_path, device=device, img_width=128, img_height=128)

encoder_decoder = Vgg19(mlff_layers, device)

# Retrieve feature maps for content and style image
# We do not need to calculate gradients for these feature maps
with torch.no_grad():
    # Encode the content and the style features
    style_features = [encoder_decoder(img) for img in style_imgs]
    content_features = encoder_decoder(content_img)

# Run the content and the style features through the Multi-Scale Feature Fusion module
multi_lvl_fusion = MultiLevelFeatureFusion()

# Get fused content features
fused_content_feats = multi_lvl_fusion.get_fused_output(content_features)

# Small test to check if output of content features preprocessing is fine
decoded_content = encoder_decoder.decoder(fused_content_feats.shape[1])(fused_content_feats)

save_image(decoded_content, 'decoded_content', out_folder)

# # The fused style features will be further preprocessed
# fused_style_feats = [multi_lvl_fusion.get_fused_output(feats) for feats in style_features]