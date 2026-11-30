
import torch
from pathlib import Path

from models.ldnet import (
    LightDehaze_Net,
    Grayscale_LightDehaze_Net
)


# -----------------------------------
# 1. Device Configuration
# -----------------------------------

device = torch.device(
    "cuda" if torch.cuda.is_available() else "cpu"
)

print("Using device:", device)


# -----------------------------------
# 2. Model Paths
# -----------------------------------

MODEL_DIR = Path(__file__).resolve().parent

RGB_MODEL_PATH = MODEL_DIR / "rgb_best_model.pth"

GRAY_MODEL_PATH = MODEL_DIR / "grayscale_best_model.pth"


# -----------------------------------
# 3. Checkpoint Loading Function
# -----------------------------------

def load_checkpoint(path):

    if not path.exists():
        raise FileNotFoundError(
            f"Model checkpoint not found: {path}"
        )

    try:
        checkpoint = torch.load(
            path,
            map_location=device,
            weights_only=True
        )

    except TypeError:
        # Compatibility with older PyTorch versions
        checkpoint = torch.load(
            path,
            map_location=device
        )

    return checkpoint


# -----------------------------------
# 4. Load RGB LDNet
# -----------------------------------

def load_rgb_model():

    model = LightDehaze_Net().to(device)

    checkpoint = load_checkpoint(RGB_MODEL_PATH)

    # RGB notebook saves a checkpoint dictionary
    state_dict = checkpoint["model_state_dict"]

    model.load_state_dict(state_dict)

    model.eval()

    print("RGB LDNet loaded successfully!")

    return model


# -----------------------------------
# 5. Load Grayscale LDNet
# -----------------------------------

def load_grayscale_model():

    model = Grayscale_LightDehaze_Net().to(device)

    checkpoint = load_checkpoint(GRAY_MODEL_PATH)

    # Grayscale notebook saves model.state_dict()
    # directly as best_model.pth.
    if "model_state_dict" in checkpoint:
        state_dict = checkpoint["model_state_dict"]
    else:
        state_dict = checkpoint

    model.load_state_dict(state_dict)

    model.eval()

    print("Grayscale LDNet loaded successfully!")

    return model


# -----------------------------------
# 6. Load Both Models
# -----------------------------------

def load_models():

    rgb_model = load_rgb_model()

    gray_model = load_grayscale_model()

    return rgb_model, gray_model, device
