
import os
import uuid
from pathlib import Path

from flask import Flask, render_template, request, url_for
from PIL import Image, ImageOps, UnidentifiedImageError
from werkzeug.utils import secure_filename

from models.load_models import load_models
from inference import dehaze_image


# -----------------------------------
# 1. Initialize Flask Application
# -----------------------------------

app = Flask(__name__)

BASE_DIR = Path(__file__).resolve().parent

UPLOAD_FOLDER = BASE_DIR / "static" / "uploads"
RESULT_FOLDER = BASE_DIR / "static" / "results"

ALLOWED_EXTENSIONS = {"jpg", "jpeg", "png"}

app.config["MAX_CONTENT_LENGTH"] = 12 * 1024 * 1024


# -----------------------------------
# 2. Create Required Directories
# -----------------------------------

UPLOAD_FOLDER.mkdir(parents=True, exist_ok=True)
RESULT_FOLDER.mkdir(parents=True, exist_ok=True)


# -----------------------------------
# 3. Load Trained Models
# -----------------------------------

print("Loading LDNet models...")

rgb_model, gray_model, device = load_models()

print("Both LDNet models are ready!")


# -----------------------------------
# 4. File Validation
# -----------------------------------

def allowed_file(filename):

    return (
        "." in filename
        and filename.rsplit(".", 1)[1].lower() in ALLOWED_EXTENSIONS
    )


# -----------------------------------
# 5. Home Route
# -----------------------------------

@app.route("/", methods=["GET", "POST"])
def index():

    result = None
    error = None

    if request.method == "POST":

        # Get uploaded image
        file = request.files.get("image")

        # Check whether a file was selected
        if file is None or file.filename == "":

            error = "Please select an image."

        elif not allowed_file(file.filename):

            error = "Only JPG, JPEG and PNG images are allowed."

        else:

            try:

                # --------------------------------
                # Read Uploaded Image
                # --------------------------------

                original_image = Image.open(file.stream)

                original_image = ImageOps.exif_transpose(
                    original_image
                ).convert("RGB")

                # --------------------------------
                # Perform LDNet Inference
                # --------------------------------

                (
                    original_rgb,
                    rgb_dehazed,
                    gray_hazy,
                    gray_dehazed
                ) = dehaze_image(
                    original_image,
                    rgb_model,
                    gray_model,
                    device
                )

                # --------------------------------
                # Generate Unique Filenames
                # --------------------------------

                token = uuid.uuid4().hex

                filename = secure_filename(file.filename)

                stem = Path(filename).stem or "image"

                original_name = f"{token}_{stem}_original.png"

                rgb_name = f"{token}_{stem}_rgb_dehazed.png"

                gray_hazy_name = f"{token}_{stem}_gray_hazy.png"

                gray_dehazed_name = f"{token}_{stem}_gray_dehazed.png"

                # --------------------------------
                # Save Uploaded and Result Images
                # --------------------------------

                original_rgb.save(
                    UPLOAD_FOLDER / original_name
                )

                rgb_dehazed.save(
                    RESULT_FOLDER / rgb_name
                )

                gray_hazy.save(
                    RESULT_FOLDER / gray_hazy_name
                )

                gray_dehazed.save(
                    RESULT_FOLDER / gray_dehazed_name
                )

                # --------------------------------
                # Prepare Results for HTML
                # --------------------------------

                result = {

                    "original": url_for(
                        "static",
                        filename=f"uploads/{original_name}"
                    ),

                    "rgb_dehazed": url_for(
                        "static",
                        filename=f"results/{rgb_name}"
                    ),

                    "gray_hazy": url_for(
                        "static",
                        filename=f"results/{gray_hazy_name}"
                    ),

                    "gray_dehazed": url_for(
                        "static",
                        filename=f"results/{gray_dehazed_name}"
                    ),

                    "filename": filename

                }

            except (UnidentifiedImageError, OSError):

                error = "Unable to read this image. Please upload a valid image."

            except Exception:

                app.logger.exception("Image dehazing failed")

                error = "Something went wrong during image processing."

    return render_template(
        "index.html",
        result=result,
        error=error
    )


# -----------------------------------
# 6. Handle Large File Uploads
# -----------------------------------

@app.errorhandler(413)
def file_too_large(error):

    return render_template(
        "index.html",
        result=None,
        error="Image size exceeds the 12 MB limit."
    ), 413


# -----------------------------------
# 7. Run Flask Application
# -----------------------------------

if __name__ == "__main__":

    app.run(debug=True)
