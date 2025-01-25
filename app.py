import gradio as gr
import numpy as np
from PIL import Image, ImageFilter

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
list_of_effects = ["Grey scale", "Text style", "Slider style", "Style"]
text = list_of_effects[1]
slider = list_of_effects[2]
style = list_of_effects[3]



def apply_image_process(image, checkbox_values, input_style=None, slider_value=None, text_box=None):
    """
    Apply the selected image processing effects.

    Args:
        image (PIL.Image): Input image.
        checkbox_values (list): Selected effects.
        input_style (PIL.Image, optional): Style image.
        slider_value (float, optional): Slider value for effect intensity.
        text_box (str, optional): Text input for text-based effect.
        ADD MORE HERE
    Returns:
        PIL.Image: Processed output image.
    """
    if not image:
        return None

    output_image = image.copy()

    # Apply grayscale effect
    if list_of_effects[0] in checkbox_values:
        output_image = output_image.convert("L")

    # Apply text style effect (example: Gaussian blur)
    if list_of_effects[1] in checkbox_values:
        try:
            a = int(text_box)
        except:
            a = 10
        output_image = output_image.filter(ImageFilter.GaussianBlur(radius=a))

    # Apply slider-based effect
    if list_of_effects[2] in checkbox_values and slider_value is not None:
        output_image = output_image.filter(ImageFilter.GaussianBlur(radius=slider_value))

    # Apply style image effect
    if list_of_effects[3] in checkbox_values and input_style:
        output_image = input_style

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
        image_input = gr.Image(label="Input Image", type="pil")
        checkbox_input = gr.CheckboxGroup(choices=list_of_effects, label="Apply Effects")

    # Effect-specific components (hidden by default) #TODO: Add new effect components here
    with gr.Row() as THIS_ROW:
        input_style = gr.Image(label="Input Style", type="pil", visible=False)
        slider_input = gr.Slider(0, 100, step=1, visible=False, label="Effect Intensity (Slider)")
        text_box = gr.Textbox(lines=3, label="Enter your text here", visible=False)

    def update_style_visibility(checkbox_values):
        """
        Update the visibility of components based on selected effects.
        #TODO: Add new effect components here.
        """
        component_mapping = [
            (style, gr.Image),
            (text, gr.Textbox),
            (slider, gr.Slider),
        ]
        re_set = [
            component_class(visible=condition_list in checkbox_values)
            for condition_list, component_class in component_mapping
        ]
        return re_set


    # Trigger visibility updates based on selected effects
    checkbox_input.change(
        fn=update_style_visibility,
        inputs=checkbox_input,
        outputs=[input_style, text_box, slider_input],
    )

    # Output Row: Display processed image
    output_image = gr.Image(apply_image_process,
                            inputs=[image_input, checkbox_input, input_style, slider_input, text_box],
                            label="Output Image", type="pil")

if __name__ == "__main__":
    demo.launch(show_error=True, show_api=False)


