import gradio as gr
import numpy as np
from PIL import Image, ImageFilter
import torch
import cv2
import os
import tempfile

# Set up text related imports and models
from text.FastTextTransfer import FastTextStyleTransfer
from text.TextMaskExtractor import TextMaskExtractor
from text.EmojiMaskExtractor import EmojiMaskExtractor
from segmentation_style_transfer import segmentation_style_transfer
from emoji_segmentation_style_transfer import _merge_content_style_segmentation_masks, emoji_segmentation_style_transfer
from multi_style_transfer.run_style_transfer import run_multi_style_transfer
from color_palette.ColorPaletteTransfer import ColorPaletteTransfer

device = 'cuda' if torch.cuda.is_available() else 'cpu'

text_transfer_model = FastTextStyleTransfer(device)
mask_extractor = TextMaskExtractor(device)
emoji_mask_extractor = EmojiMaskExtractor(device)

# Set up temporary directory used for processed videos
video_temp_dir = tempfile.TemporaryDirectory()

"""
This script demonstrates an interactive image processing application using Gradio.

### How to Add New Effects:
1. **List the Effect**: Add the name of your new effect to the `list_of_effects`.
2. **Create UI Components**:
    - Define the Gradio component(s) required for your effect (e.g., slider, text box, etc.) AND SET VISIBILITY TO FALSE.
    - Add these components to `THIS_ROW`.
3. **Update Visibility Logic**:
    - Include the new component(s) in the `update_style_visibility` function.
4. **Integrate Effect Logic**:
    - Modify the `apply_image_process` function to implement the new effect logic using the provided inputs. INCLUDING THE FUNCTION DEFINITION.
5. **Update Inputs**:
    - Add your new components to the `inputs` argument of the `output_image` Gradio component. 

### Example:
This script includes examples of:
- Grayscale conversion
- Text-based effect application
- Slider-based effect adjustment
- Style image application
"""

# List of available MAIN effects
list_of_effects = ["Convert Output to Grayscale", "Text-Based Effects", "Gaussian Blur", "Style Tranfer TODO", "Mixed Style Transfer", "Color Palette Transfer"]
text = list_of_effects[1]
slider = list_of_effects[2]
style = list_of_effects[3]
mixed_style = list_of_effects[4]
color_palette = list_of_effects[5]

# List of available text effects (visible if text style is selected)
list_of_text_effects = [
    "Text-Based Style Transfer", # perform style transfer: no masking
    "Location Masking", # content mask only
    "Style Masking", # emoji style mask only
]
text_style_transfer = list_of_text_effects[0]
text_location_masking = list_of_text_effects[1]
text_style_masking = list_of_text_effects[2]

def apply_image_process(image_filepath, checkbox_values, input_style=None, slider_value=None, text_checkbox_values=None, text_box=None, text_location_box=None, text_style_masking_box=None, text_masked_transfer_edge_smoothing=None, text_masked_style_strength=None, style_img_weight=None, style_image1=None, style_image2=None):
    """
    Apply the selected image processing effects.

    Args:
        image_filepath (gr.Image): Input image filepath.
        checkbox_values (list): Selected main effects.
        input_style (PIL.Image, optional): Style image.
        slider_value (float, optional): Slider value for gaussian blur intensity.
        text_checkbox_values (list, optional): Selected text effects
        text_box (str, optional): Selected text style
        text_location_box (str, optional): Selected text mask
        text_style_masking_box (str, optional): Selected text style
        no_style_images (int, optional): Selected number of style images.
        AND MORE...
    Returns:
        PIL.Image: Processed output image in "L" or "RGB" format
    """
    # Load image in from filepath
    image = None
    if image_filepath:
        image = Image.open(image_filepath)
        output_image = image.copy()

    if list_of_effects[1] in checkbox_values: # if text-based is selected
        if not image and list_of_text_effects[1] not in text_checkbox_values and list_of_text_effects[2] not in text_checkbox_values:
            # No input image, no input content mask, no input style mask: return nothing
            return None
        
        if image and list_of_text_effects[0] in text_checkbox_values and list_of_text_effects[1] in text_checkbox_values and list_of_text_effects[2] in text_checkbox_values:
            # We have an input image, want to do style transfer, have a content mask prompt, and a style mask prompt
            # Do content and style masked style transfer!
            style_transfer_prompt =  text_box
            content_mask_prompt = text_location_box
            style_mask_prompt = text_style_masking_box
            style_strength = text_masked_style_strength if text_masked_style_strength else 1.5

            if not style_transfer_prompt or not content_mask_prompt or not style_mask_prompt:
                # Ensure prompts are complete
                return None
            
            mask = mask_extractor.perform_mask_extraction(image_filepath, content_mask_prompt)
            emoji_mask = emoji_mask_extractor.perform_emoji_mask_extraction(style_mask_prompt)
            processed_img = text_transfer_model.perform_transfer(image, style_transfer_prompt)
            output_image = emoji_segmentation_style_transfer(image, processed_img, mask, emoji_mask, style_strength=style_strength)

        elif image and list_of_text_effects[0] in text_checkbox_values and list_of_text_effects[1] in text_checkbox_values and list_of_text_effects[2] not in text_checkbox_values:
            # We have an input image, want to do style transfer, have a content mask prompt, and don't have a style mask prompt
            # Do content masked style transfer!
            style_transfer_prompt =  text_box
            content_mask_prompt = text_location_box
            edge_smoothing = text_masked_transfer_edge_smoothing if text_masked_transfer_edge_smoothing else 5

            if not style_transfer_prompt or not content_mask_prompt:
                # Ensure prompts are complete
                return None
            
            mask = mask_extractor.perform_mask_extraction(image_filepath, content_mask_prompt)
            processed_img = text_transfer_model.perform_transfer(image, style_transfer_prompt)
            output_image = segmentation_style_transfer(image, processed_img, mask, edge_smoothing=edge_smoothing)

        elif image and list_of_text_effects[0] in text_checkbox_values and list_of_text_effects[1] not in text_checkbox_values and list_of_text_effects[2] not in text_checkbox_values:
            # We have an input image, want to do style transfer, don't have a content mask prompt, and don't have a style mask prompt
            # Do unmasked style transfer!
            style_transfer_prompt =  text_box

            if not style_transfer_prompt:
                # Ensure prompts are complete
                return None
            
            output_image = text_transfer_model.perform_transfer(image, style_transfer_prompt)

        elif image and list_of_text_effects[0] not in text_checkbox_values and list_of_text_effects[1] in text_checkbox_values and list_of_text_effects[2] not in text_checkbox_values:
            # We have an input image, don't want to do style transfer, we do have a content mask prompt, and don't have a style mask prompt
            # Get the content mask by itself!
            content_mask_prompt = text_location_box

            if not content_mask_prompt:
                # Ensure prompts are complete
                return None
            
            mask = mask_extractor.perform_mask_extraction(image_filepath, content_mask_prompt)
            output_image = Image.fromarray(mask).convert("L")

        elif list_of_text_effects[0] not in text_checkbox_values and list_of_text_effects[1] not in text_checkbox_values and list_of_text_effects[2] in text_checkbox_values:
            # We may or may not have an input image, don't want to do style transfer, we don't have a content mask prompt, and do have a style mask prompt
            # Get the emoji mask by itself!
            style_mask_prompt = text_style_masking_box

            if not style_mask_prompt:
                # Ensure prompts are complete
                return None
            
            mask = emoji_mask_extractor.perform_emoji_mask_extraction(style_mask_prompt)
            output_image = Image.fromarray(mask.astype(np.uint8)*255).convert("L")

        elif image and list_of_text_effects[0] not in text_checkbox_values and list_of_text_effects[1] in text_checkbox_values and list_of_text_effects[2] in text_checkbox_values:
            # We have an input image, don't want to do style transfer, we do have a content mask prompt, and do have a style mask prompt
            # Create the emoji/location merged mask!
            content_mask_prompt = text_location_box
            style_mask_prompt = text_style_masking_box

            if not content_mask_prompt or not style_mask_prompt:
                # Ensure prompts are complete
                return None
            
            mask = mask_extractor.perform_mask_extraction(image_filepath, content_mask_prompt)
            emoji_mask = emoji_mask_extractor.perform_emoji_mask_extraction(style_mask_prompt)
            merged_mask = _merge_content_style_segmentation_masks(mask, emoji_mask)
            output_image = Image.fromarray((merged_mask*255).astype(np.uint8)).convert("L")

        else: # current text options are valid
            return None

    elif list_of_effects[4] in checkbox_values:

        # Define the channel-wise mean and standard deviation used for VGG training
        vgg_mean = torch.tensor([0.485, 0.456, 0.406]).to(device)
        vgg_std = torch.tensor([0.229, 0.224, 0.225]).to(device)

        # Define hyperparameters with which to run the (multi-)style transfer
        num_steps = 400
        random_init = False
        w_style = 5e5
        w_content = 1
        w_tv = 2e1
        w_edge = 2e1
        channel_attention = True # whether to apply channel attention when computing the content loss

        if image and style_image1 and style_image2 and style_img_weight:
            # With 2 style images we can have multi-style transfer

            style1 = Image.open(style_image1)
            style2 = Image.open(style_image2)

            style_weight = style_img_weight
            output_image = run_multi_style_transfer(vgg_mean, vgg_std, image, style1, style2,
                                                    num_steps=num_steps, random_init=random_init, w_style=w_style,
                                                    w_content=w_content, w_tv=w_tv, w_edge=w_edge,
                                                    channel_attention=channel_attention, style_img_weight=style_weight)
        else:
            # For now return None
            return None

    elif list_of_effects[5] in checkbox_values:

        color_palette_transfer = ColorPaletteTransfer()
        if image_filepath and input_style:
            print(input_style)
            output_image = color_palette_transfer.color_transfer_pipeline(image_filepath, input_style)
        else:
            return None

    else: # if text-based is not selected
        if not image:
            return None

        output_image = image.copy()

        # Apply style image effect
        if list_of_effects[3] in checkbox_values and input_style:
            #TODO
            output_image = input_style

        # TODO: add more processes...


    # Apply grayscale effect
    if list_of_effects[0] in checkbox_values:
        output_image = output_image.convert("L")

    # Apply slider-based effect
    if list_of_effects[2] in checkbox_values and slider_value is not None:
        output_image = output_image.filter(ImageFilter.GaussianBlur(radius=slider_value))

        
    return output_image

def apply_video_process(video_filepath, checkbox_values, input_style=None, slider_value=None, text_checkbox_values=None, text_box=None, text_location_box=None, text_style_masking_box=None, text_masked_transfer_edge_smoothing=None, text_masked_style_strength=None):
    """
    Apply the selected image processing effects on a video. Save the video in a temporary directory.

    Args:
        video_filepath (gr.Video): Input video filepath.
        checkbox_values (list): Selected main effects.
        input_style (PIL.Image, optional): Style image.
        slider_value (float, optional): Slider value for gaussian blur intensity.
        text_checkbox_values (list, optional): Selected text effects
        text_box (str, optional): Selected text style
        text_location_box (str, optional): Selected text mask
        text_style_masking_box (str, optional): Selected text style mask
        AND MORE...
    Returns:
        output_video_filepath (str): Processed output video filepath
    """
    # If no input video, return an empty video
    if not video_filepath:
        return None
    
    # Open the input video
    cap = cv2.VideoCapture(video_filepath)
    fps = cap.get(cv2.CAP_PROP_FPS) # get fps of original image
    num_frames = int(cap.get(cv2.CAP_PROP_FRAME_COUNT)) # get number of frames in original image
    frames = [] # to store list of processed np array frames to be written to the video (in cv2 BGR format)
    # Temporary directory to store image frames (because apply_image_process requires image filepaths)
    with tempfile.TemporaryDirectory() as temp_dir:
        frame_count = 0
        while cap.isOpened(): # while video is open
            ret, frame = cap.read() # get frame
            if not ret: # if frame unsuccessfully read, video is no longer playing so break
                break

            # Convert the frame to image file and save temporarily
            frame_filename = os.path.join(temp_dir, f"frame_{frame_count}.jpg")
            cv2.imwrite(frame_filename, frame)

            # Apply image processing to each frame
            processed_frame = apply_image_process(frame_filename, checkbox_values, input_style, slider_value, text_checkbox_values, text_box, text_location_box, text_style_masking_box, text_masked_transfer_edge_smoothing, text_masked_style_strength)

            # Convert PIL image to numpy array BGR format for video saving later
            if processed_frame.mode == 'RGB':
                # Convert RGB PIL to BGR for OpenCV
                processed_frame = cv2.cvtColor(np.array(processed_frame), cv2.COLOR_RGB2BGR)
            elif processed_frame.mode == 'L': # grayscale
                    # Convert grayscale PIL to BGR for OpenCV
                    processed_frame = cv2.cvtColor(np.array(processed_frame), cv2.COLOR_GRAY2BGR)
            else:
                print("WARNING: Returned processed image is in weird non-PIL format...")
            
            # Append frame
            frames.append(processed_frame)

            print(f"Finished processing frame: {frame_count + 1} out of {num_frames}") # Status message

            frame_count += 1

        cap.release() # Release the input video

    # If frames were processed, create the video
    if len(frames) > 0:
        # Define temporary output video filepath
        output_video_filepath = os.path.join(video_temp_dir.name, "output_video.mp4")

        # Define output video format and codec
        f_height, f_width, _ = frames[0].shape
        fourcc = cv2.VideoWriter_fourcc(*'avc1') # standard browser codec with mp4 files
        out = cv2.VideoWriter(output_video_filepath, fourcc, fps, (f_width, f_height))

        # Write frames in video
        for frame in frames:
            out.write(frame)

        # Release output video
        out.release()
    
        print(f"Current output video temporarily saved at: {output_video_filepath}")
        return output_video_filepath
    else: # if no frames returned, return empty video filepath
        return None


css = """
#img-display-container {
    max-height: 100vh;
}
#img-display-input {
    max-height: 80vh;
}
#img-display-output {
    max-height: 80vh;
}
#download {
    height: 62px;
}
"""

title = "Image Processing Demo"
description = "Apply various style effect, Group 16"
with gr.Blocks(css=css) as demo:
    gr.Markdown(title)
    gr.Markdown(description)

    # Choice Row: Does the user want to process a video or an image
    with gr.Row():
        input_type = gr.Radio(choices=["Image", "Video"], label="Select Input Type", value="Image")

    # Input Row: Image/Video input and main effect selection
    with gr.Row():
        image_input = gr.Image(label="Input Image", type="filepath")
        video_input = gr.Video(label="Input Video", visible=False)
        checkbox_input = gr.CheckboxGroup(choices=list_of_effects, label="Apply Effects")

    # Effect-specific components (hidden by default) #TODO: Add new effect components here
    with gr.Row() as THIS_ROW:
        input_style = gr.Image(label="Input Style", type="pil", visible=False)
        slider_input = gr.Slider(0, 50, step=1, visible=False, label="Gaussian Blur Intensity (Slider)")
        style_image_weight = gr.Slider(minimum=0, maximum=1, step=0.1, value=0, visible=False, label="Style Image Weight")

    # Text Effect specific components (hidden by default, only shown when "Text-Based Effects" is selected in main effects)
    with gr.Row() as TEXT_ROW:
        text_specific_style_checkbox = gr.CheckboxGroup(choices=list_of_text_effects, label="Choose your text-specific effects", visible=False)
        text_style_transfer_text_box = gr.Textbox(lines=1, label="Enter what style you want:", placeholder="fire", visible=False)
        location_masking_text_box = gr.Textbox(lines=1, label="Enter what in your input image you want to process:", visible=False, placeholder="boat")
        style_masking_text_box = gr.Textbox(lines=1, label="Enter what style you want to mask:", visible=False, placeholder="fire")

    with gr.Row() as TEXT_OPTIONS_ROW:
        text_masked_transfer_edge_smoothing = gr.Slider(0, 20, value=5, step=1, visible=False, label="Mask Edge Smoothing (Slider)")
        text_masked_style_strength = gr.Slider(0, 10, step=0.25, value=1.5, visible=False, label="Masked Style Strength (Slider)")

    with gr.Row() as STYLE_MIXING_ROW:
        style_image1 = gr.Image(label=f"Style Image 1", type="filepath", visible=False)
        style_image2 = gr.Image(label=f"Style Image 1", type="filepath", visible=False)

    # Start process row for images
    with gr.Row() as ADMIN_ROW:
        start_button = gr.Button("Start Processing Image")

    # Start process row for videos (default: hidden)
    with gr.Row(visible=False) as VIDEO_ADMIN_ROW:
        video_start_button = gr.Button("Start Processing Video")

    def update_style_visibility(checkbox_values):
        """
        Update the visibility of components based on selected effects.
        #TODO: Add new effect components here.
        """
        component_mapping = [
            ([style, color_palette], gr.Image),
            ([text], gr.CheckboxGroup),
            ([slider], gr.Slider),
            ([text], gr.Row),
            ([text], gr.Row),
            ([mixed_style], gr.Number),
            ([mixed_style], gr.Image),
            ([mixed_style], gr.Image),
        ]

        re_set = [
            component_class(visible=(any(elem in checkbox_values for elem in condition_list)))
            for condition_list, component_class in component_mapping
        ]
        return re_set


    # Trigger visibility updates based on selected effects
    checkbox_input.change(
        fn=update_style_visibility,
        inputs=checkbox_input,
        outputs=[input_style, text_specific_style_checkbox, slider_input, TEXT_ROW, TEXT_OPTIONS_ROW, style_image_weight,
                 style_image1, style_image2],
    )

    def update_start_button_text(button, wait=False, process="process"):
        if wait:
            button.update(label=f"Please wait until {process} is finished. This can last a few minutes.")
        else:
            button.update(label="Start Processing Image")

    def update_text_style_visibility(checkbox_values):
        """
        Update the visibility of text related components based on selected effects.
        """
        component_mapping = [
            (text_style_transfer, gr.Textbox),
            (text_location_masking, gr.Textbox),
            (text_style_masking, gr.Textbox),
        ]
        re_set = [
            component_class(visible=(condition_list in checkbox_values))
            for condition_list, component_class in component_mapping
        ]

        # Handle custom sliders for specific text settings
        re_set += [
            gr.Slider(visible=(True if text_style_transfer in checkbox_values and text_location_masking in checkbox_values and text_style_masking not in checkbox_values else False)),
            gr.Slider(visible=(True if text_style_transfer in checkbox_values and text_location_masking in checkbox_values and text_style_masking in checkbox_values else False)),
        ]

        return re_set

    # Trigger visibility updates based on selected effects
    text_specific_style_checkbox.change(
        fn=update_text_style_visibility,
        inputs=text_specific_style_checkbox,
        outputs=[text_style_transfer_text_box, location_masking_text_box, style_masking_text_box, text_masked_transfer_edge_smoothing, text_masked_style_strength],
    )

    # Output Row: Display processed image
    output_image = gr.Image(label="Output Image", type="pil")
    start_button.click(
        fn=apply_image_process,
        inputs=[image_input, checkbox_input, input_style, slider_input, text_specific_style_checkbox, text_style_transfer_text_box, location_masking_text_box, style_masking_text_box, text_masked_transfer_edge_smoothing, text_masked_style_strength, style_image_weight, style_image1, style_image2],
        outputs=output_image
    )

    # Output Row: Display processed video (hidden by default)
    output_video = gr.Video(label="Output Video", visible=False, format='mp4')
    video_start_button.click(
        fn=apply_video_process,
        inputs=[video_input, checkbox_input, input_style, slider_input, text_specific_style_checkbox, text_style_transfer_text_box, location_masking_text_box, style_masking_text_box, text_masked_transfer_edge_smoothing, text_masked_style_strength],
        outputs=output_video
    )

    # Switch between image and video input visibility
    def toggle_input_type(selected_type):
        """
        Update the visibility of input related components based on selected input type.
        """
        if selected_type == "Image":
            return [gr.Image(visible=True), gr.Video(visible=False), gr.Row(visible=True), gr.Row(visible=False), gr.Image(visible=True), gr.Video(visible=False)]
        else:
            return [gr.Image(visible=False), gr.Video(visible=True), gr.Row(visible=False), gr.Row(visible=True), gr.Image(visible=False), gr.Video(visible=True)]
        
    # Trigger visibility updates based on selected input type
    input_type.change(
        fn=toggle_input_type,
        inputs=input_type,
        outputs=[image_input, video_input, ADMIN_ROW, VIDEO_ADMIN_ROW, output_image, output_video]
    )

if __name__ == "__main__":
    demo.launch(show_error=True, show_api=False)
    video_temp_dir.cleanup() # clean up temporary directory used for processed videos


