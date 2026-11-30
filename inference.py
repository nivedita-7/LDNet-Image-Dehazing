
import torch
import numpy as np
from PIL import Image

from image_utils import preprocess_image


# -----------------------------------
# 1. Convert Tensor to PIL Image
# -----------------------------------

def tensor_to_image(tensor):

    """
    Convert model output tensor into a PIL image.
    """

    # Remove batch dimension
    tensor = tensor.squeeze(0)

    # Move tensor to CPU
    tensor = tensor.detach().cpu()

    # Clamp pixel values
    tensor = torch.clamp(tensor, 0, 1)

    # Convert to NumPy
    array = tensor.numpy()

    # Convert CHW to HWC for RGB
    if array.shape[0] == 3:
        array = np.transpose(array, (1, 2, 0))
    else:
        array = array.squeeze(0)

    # Convert [0,1] to [0,255]
    array = (array * 255).round().astype(np.uint8)

    return Image.fromarray(array)


# -----------------------------------
# 2. LDNet Inference Function
# -----------------------------------

def dehaze_image(image, rgb_model, gray_model, device):

    """
    Perform RGB and Grayscale dehazing.

    Returns:
        original_rgb
        rgb_dehazed
        gray_hazy
        gray_dehazed
    """

    # Preprocess uploaded image
    (
        original_rgb,
        gray_hazy,
        rgb_tensor,
        gray_tensor
    ) = preprocess_image(image, device)

    # --------------------------------
    # RGB LDNet Inference
    # --------------------------------

    with torch.no_grad():

        rgb_output = rgb_model(rgb_tensor)

        rgb_output = torch.clamp(rgb_output, 0, 1)

        # --------------------------------
        # Grayscale LDNet Inference
        # --------------------------------

        gray_output = gray_model(gray_tensor)

        gray_output = torch.clamp(gray_output, 0, 1)

    # --------------------------------
    # Convert Outputs to PIL Images
    # --------------------------------

    rgb_dehazed = tensor_to_image(rgb_output).convert("RGB")

    gray_dehazed = tensor_to_image(gray_output).convert("L")

    # Return all results
    return (
        original_rgb,
        rgb_dehazed,
        gray_hazy,
        gray_dehazed
    )
