
import torch
from PIL import Image, ImageOps
from torchvision import transforms


# Convert PIL images to tensors
to_tensor = transforms.ToTensor()


def preprocess_image(image, device):

    """
    Preprocess an uploaded image for both LDNet models.

    Parameters:
        image: Uploaded PIL image
        device: CPU or CUDA device

    Returns:
        original_rgb: Original RGB image
        gray_image: Grayscale PIL image
        rgb_tensor: RGB input tensor
        gray_tensor: Grayscale input tensor
    """

    # --------------------------------
    # 1. Correct image orientation
    # --------------------------------

    image = ImageOps.exif_transpose(image)

    # --------------------------------
    # 2. Convert to RGB
    # --------------------------------

    original_rgb = image.convert("RGB")

    # --------------------------------
    # 3. Convert RGB to Grayscale
    # --------------------------------

    gray_image = original_rgb.convert("L")

    # --------------------------------
    # 4. Convert RGB image to tensor
    # --------------------------------

    rgb_tensor = to_tensor(original_rgb)

    # Add batch dimension
    rgb_tensor = rgb_tensor.unsqueeze(0)

    # Move to CPU/GPU
    rgb_tensor = rgb_tensor.to(device)

    # --------------------------------
    # 5. Convert Grayscale to tensor
    # --------------------------------

    gray_tensor = to_tensor(gray_image)

    # Add batch dimension
    gray_tensor = gray_tensor.unsqueeze(0)

    # Move to CPU/GPU
    gray_tensor = gray_tensor.to(device)

    return (
        original_rgb,
        gray_image,
        rgb_tensor,
        gray_tensor
    )
