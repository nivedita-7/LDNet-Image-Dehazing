
# LDNet Image Dehazing

A deep learning-based image dehazing web application built using Flask and PyTorch. The application integrates two trained LDNet models to remove haze from input images.

## Features

- Upload hazy images in JPG, JPEG, and PNG formats.
- RGB image dehazing using the trained RGB LDNet model.
- Grayscale image conversion and dehazing using the Grayscale LDNet model.
- Side-by-side comparison of original and dehazed images.
- Download all generated results.
- Supports CPU-based inference.

## Models

This project integrates two trained models:

1. **RGB LDNet:** Performs dehazing on three-channel colour images.
2. **Grayscale LDNet:** Performs dehazing on single-channel grayscale images.

## Technologies Used

- Python
- PyTorch
- Torchvision
- Flask
- NumPy
- Pillow
- HTML
- CSS

## Project Structure

```text
LDNet-Image-Dehazing/
│
├── app.py
├── inference.py
├── image_utils.py
├── requirements.txt
│
├── models/
│   ├── ldnet.py
│   ├── load_models.py
│   ├── rgb_best_model.pth
│   └── grayscale_best_model.pth
│
├── templates/
│   └── index.html
│
└── static/
    ├── css/
    │   └── style.css
    ├── uploads/
    └── results/
```

## Installation

### 1. Clone the repository

```bash
git clone https://github.com/nivedita-7/LDNet-Image-Dehazing.git
cd LDNet-Image-Dehazing
```

### 2. Create a virtual environment

```bash
python -m venv venv
```

Activate it on Windows:

```bash
venv\Scripts\activate
```

### 3. Install dependencies

```bash
pip install -r requirements.txt
```

## Run the Application

```bash
python app.py
```

Open the following URL in your browser:

```text
http://127.0.0.1:5000/
```

Upload a hazy image to obtain RGB and grayscale dehazed results.

## Model Checkpoints

The trained model checkpoints are included in the `models/` directory.

## Author

MTech Student | Machine Learning and Deep Learning
