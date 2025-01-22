import numpy as np
from PIL import Image

def segmentation_style_transfer(content_image, style_image, segmentation_mask):
    """
    Merges a content and style image based on the segmentation mask. Where the mask is True, will take pixels from style image.
    Where mask is False, will take pixels from content image.

    NOTE: expects content and style images to have same number of channels
    NOTE: when the dimensions of the content and style image differ, will assume these images had extra pixels added to the borders 
        due to CNN padding rounding, will crop out the middle box of the larger image for the merge

    Args:
        content_image (PIL Image): PIL image of original image
        style_image (PIL Image): PIL image of original image in new style
        segmentation_mask (NP array): True/False array of shape HxW

    Returns:
        merged_image (PIL Image): PIL image of the merged style and content images according to the mask
    """
    # convert images to np arrays
    content_array = np.array(content_image) # HxWx3
    style_array = np.array(style_image) # HxWx3

    # ensure dimensions of images are the same, crop the larger image smaller if not
    # can be different due to padding roundings during the creation of the style image
    c_H, c_W, c_C = content_array.shape
    s_H, s_W, s_C = style_array.shape
    if c_H < s_H: # if content image's height is smaller than style images
        left_offset = (s_H - c_H) // 2
        style_array = style_array[left_offset:left_offset+c_H, :, :] # reduce size of style image
    elif s_H < c_H: # if style image's height is smaller than content images
        left_offset = (c_H - s_H) // 2
        content_array = content_array[left_offset:left_offset+s_H, :, :] # reduce size of content image
        segmentation_mask = segmentation_mask[left_offset:left_offset+s_H, :] # and mask (since it was created based on content image)

    if c_W < s_W: # if content image's width is smaller than style images
        left_offset = (s_W - c_W) // 2
        style_array = style_array[:, left_offset:left_offset+c_W, :] # reduce size of style image
    elif s_W < c_W: # if style image's width is smaller than content images
        left_offset = (c_W - s_W) // 2
        content_array = content_array[:, left_offset:left_offset+s_W, :] # reduce size of content image
        segmentation_mask = segmentation_mask[:, left_offset:left_offset+s_W] # and mask (since it was created based on content image)

    # broadcast segmentation mask to channels
    segmentation_mask_broadcasted = np.repeat(segmentation_mask[:, :, np.newaxis], c_C, axis=2)
    
    # Merge the images
    merged_array = np.where(segmentation_mask_broadcasted > 0, style_array, content_array)

    # Convert the merged array to a pil image
    merged_image = Image.fromarray(merged_array)

    return merged_image