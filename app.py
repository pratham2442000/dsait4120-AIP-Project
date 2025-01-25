import gradio as gr
import numpy as np
from PIL import Image, ImageFilter
import torch

from text.FastTextTransfer import FastTextStyleTransfer
from text.TextMaskExtractor import TextMaskExtractor
from text.EmojiMaskExtractor import EmojiMaskExtractor
from segmentation_style_transfer import segmentation_style_transfer
from emoji_segmentation_style_transfer import _merge_content_style_segmentation_masks, emoji_segmentation_style_transfer

device = 'cuda' if torch.cuda.is_available() else 'cpu'

text_transfer_model = FastTextStyleTransfer(device)
mask_extractor = TextMaskExtractor(device)
emoji_mask_extractor = EmojiMaskExtractor(device)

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

# List of available effects
list_of_effects = ["Convert Output to Grayscale", "Text-Based Effects", "Gaussian Blur", "Style Tranfer TODO"]
text = list_of_effects[1]
slider = list_of_effects[2]
style = list_of_effects[3]

# List of available text effects (visible if text style is selected)
list_of_text_effects = [
    "Text-Based Style Transfer", # perform style transfer: no masking
    "Location Masking", # content mask only
    "Style Masking", # emoji style mask only
]
text_style_transfer = list_of_text_effects[0]
text_location_masking = list_of_text_effects[1]
text_style_masking = list_of_text_effects[2]

def apply_image_process(image_filepath, checkbox_values, input_style=None, slider_value=None, text_checkbox_values=None, text_box=None, text_location_box=None, text_style_masking_box=None):
    """
    Apply the selected image processing effects.

    Args:
        image_filepath (gr.Image): Input image filepath.
        checkbox_values (list): Selected main effects.
        input_style (PIL.Image, optional): Style image.
        slider_value (float, optional): Slider value for effect intensity.
        text_checkbox_values (list, optional): Selected text effects
        text_box (str, optional): Selected text style
        text_location_box (str, optional): Selected text mask
        text_style_masking_box (str, optional): Selected text style mask
        AND MORE...
    Returns:
        PIL.Image: Processed output image.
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

            if not style_transfer_prompt or not content_mask_prompt or not style_mask_prompt:
                # Ensure prompts are complete
                return None
            
            mask = mask_extractor.perform_mask_extraction(image_filepath, content_mask_prompt)
            emoji_mask = emoji_mask_extractor.perform_emoji_mask_extraction(style_mask_prompt)
            processed_img = text_transfer_model.perform_transfer(image, style_transfer_prompt)
            output_image = emoji_segmentation_style_transfer(image, processed_img, mask, emoji_mask, style_strength=1.5) # TODO style strength

        elif image and list_of_text_effects[0] in text_checkbox_values and list_of_text_effects[1] in text_checkbox_values and list_of_text_effects[2] not in text_checkbox_values:
            # We have an input image, want to do style transfer, have a content mask prompt, and don't have a style mask prompt
            # Do content masked style transfer!
            style_transfer_prompt =  text_box
            content_mask_prompt = text_location_box

            if not style_transfer_prompt or not content_mask_prompt:
                # Ensure prompts are complete
                return None
            
            mask = mask_extractor.perform_mask_extraction(image_filepath, content_mask_prompt)
            processed_img = text_transfer_model.perform_transfer(image, style_transfer_prompt)
            output_image = segmentation_style_transfer(image, processed_img, mask, edge_smoothing=True) #TODO edge smoothing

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
            output_image = Image.fromarray(mask)

        elif list_of_text_effects[0] not in text_checkbox_values and list_of_text_effects[1] not in text_checkbox_values and list_of_text_effects[2] in text_checkbox_values:
            # We may or may not have an input image, don't want to do style transfer, we don't have a content mask prompt, and do have a style mask prompt
            # Get the emoji mask by itself!
            style_mask_prompt = text_style_masking_box

            if not style_mask_prompt:
                # Ensure prompts are complete
                return None
            
            mask = emoji_mask_extractor.perform_emoji_mask_extraction(style_mask_prompt)
            output_image = Image.fromarray(mask.astype(np.uint8)*255)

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
            output_image = Image.fromarray((merged_mask*255).astype(np.uint8))

        else: # current text options are valid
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

    # Input Row: Image input and effect selection
    with gr.Row():
        image_input = gr.Image(label="Input Image", type="filepath")
        checkbox_input = gr.CheckboxGroup(choices=list_of_effects, label="Apply Effects")

    # Effect-specific components (hidden by default) #TODO: Add new effect components here
    with gr.Row() as THIS_ROW:
        input_style = gr.Image(label="Input Style", type="pil", visible=False)
        slider_input = gr.Slider(0, 50, step=1, visible=False, label="Gaussian Blur Intensity (Slider)")

    with gr.Row() as TEXT_ROW:
        text_specific_style_checkbox = gr.CheckboxGroup(choices=list_of_text_effects, label="Choose your text-specific effects", visible=False)
        text_style_transfer_text_box = gr.Textbox(lines=1, label="Enter what style you want:", placeholder="fire", visible=False)
        location_masking_text_box = gr.Textbox(lines=1, label="Enter what in your input image you want to process:", visible=False, placeholder="boat")
        style_masking_text_box = gr.Textbox(lines=1, label="Enter what style you want to mask:", visible=False, placeholder="fire")

    with gr.Row() as ADMIN_ROW:
        start_button = gr.Button("Start Processing")

    def update_style_visibility(checkbox_values):
        """
        Update the visibility of components based on selected effects.
        #TODO: Add new effect components here.
        """
        component_mapping = [
            (style, gr.Image),
            (text, gr.CheckboxGroup),
            (slider, gr.Slider),
            (text, gr.Row)
        ]

        re_set = [
            component_class(visible=(condition_list in checkbox_values))
            for condition_list, component_class in component_mapping
        ]
        return re_set


    # Trigger visibility updates based on selected effects
    checkbox_input.change(
        fn=update_style_visibility,
        inputs=checkbox_input,
        outputs=[input_style, text_specific_style_checkbox, slider_input, TEXT_ROW],
    )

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
        return re_set
    
    # Trigger visibility updates based on selected effects
    text_specific_style_checkbox.change(
        fn=update_text_style_visibility,
        inputs=text_specific_style_checkbox,
        outputs=[text_style_transfer_text_box, location_masking_text_box, style_masking_text_box],
    )

    # Output Row: Display processed image
    output_image = gr.Image(label="Output Image", type="pil")
    start_button.click(
        fn=apply_image_process,
        inputs=[image_input, checkbox_input, input_style, slider_input, text_specific_style_checkbox, text_style_transfer_text_box, location_masking_text_box, style_masking_text_box],
        outputs=output_image
    )

if __name__ == "__main__":
    demo.launch(show_error=True, show_api=False)


