# 🔍 Really Simple CAPTCHA Solver

An end-to-end computer vision and deep learning pipeline built with **Keras (TensorFlow)** and **OpenCV** to decode 4-character alphanumeric **Really Simple CAPTCHAs**. 

Inspired by Adam Geitgey’s classic approach to breaking CAPTCHA systems, this project combines classical image processing for character segmentation with a Convolutional Neural Network (CNN) for single-character classification.

> **Disclaimer & Scope:** This project was built strictly for educational purposes to explore computer vision preprocessing, contour detection, and CNN architectures. It is specifically designed to solve basic, single-layer **Really Simple CAPTCHAs**—not modern, heavily distorted, or behavioral CAPTCHA systems (such as reCAPTCHA or hCaptcha).

---

## 🖼️ Demo

Here is the interactive **Gradio** interface in action, showing the uploaded CAPTCHA, detected character bounding boxes, and predicted output:

<img src="assets/gradio_demo.png" alt="Gradio Interface Demo" width="100%" />

---

## 🧠 How It Works

Instead of training a model to read an entire 4-character string at once, the pipeline breaks the problem down into two stages:

1. **Image Preprocessing & Segmentation (OpenCV)**
   - Converts the input image to grayscale and adds padding around the borders.
   - Applies Otsu's thresholding to convert the image into a crisp binary mask.
   - Detects contours to locate individual character bounding boxes.
   - Applies a width-to-height heuristic to split wide contours when two characters touch or slightly overlap.
   - Crops, pads, and resizes each extracted character to a uniform `20x20` grayscale image.

2. **Character Recognition (Keras CNN)**
   - Passes each isolated character image through a custom Convolutional Neural Network trained on labeled character crops.
   - Outputs predicted probabilities across all alphanumeric classes (`A–Z`, `0–9`) and stitches the 4 predictions back together in left-to-right order.

---

## 📊 Model Performance

| Metric | Score |
| :--- | :--- |
| **Single-Character Test Accuracy** | `99.77%` |
| **Average Inference Time** | `120 ms / image` |

---

## 🛠️ Tech Stack

- **Deep Learning:** Keras, TensorFlow
- **Computer Vision:** OpenCV (`cv2`), imutils, NumPy
- **Data Processing:** scikit-learn (`LabelBinarizer`)
- **Web Interface:** Gradio

---

## 📂 Project Structure

```text
├── assets/
│   └── gradio_demo.png                          # Screenshot of Gradio UI & predictions
├── dataset/
│   ├── generated_captcha_images.zip             # Zipped raw 4-character CAPTCHA images
│   └── extracted_letter_images.zip              # Zipped segmented single-character crops
├── src_code/
│   ├── extract_single_letters_from_captcha.py   # Step 1: OpenCV contour extraction
│   ├── train_model.py                           # Step 2: Keras CNN definition & training
│   └── solve_captcha_with_model.py              # Step 3: End-to-end inference & Gradio UI
├── captcha_model.hdf5                           # Trained Keras model weights
├── model_labels.dat                             # Saved LabelBinarizer class mappings
├── requirements.txt
└── README.md
```

---

## 🚀 Getting Started

### 1. Clone the Repository
```bash
git clone https://github.com<your-username>/<your-repo-name>.git
cd <your-repo-name>
```

### 2. Install Dependencies
```bash
pip install -r requirements.txt
```

### 3. Extract the Datasets
Unzip the archives inside the `dataset/` folder before running the scripts:
```bash
unzip dataset/generated_captcha_images.zip -d dataset/
unzip dataset/extracted_letter_images.zip -d dataset/
```

### 4. Run the Pipeline

**Step 1: Extract single characters from raw CAPTCHAs**
```bash
python src_code/extract_single_letters_from_captcha.py
```

**Step 2: Train the Keras CNN model**
```bash
python src_code/train_model.py
```

**Step 3: Run inference / launch the Gradio interface**
```bash
python src_code/solve_captcha_with_model.py
```

---

## ⚠️ Limitations & Future Improvements

- **Designed Only for Simple CAPTCHAs:** This pipeline relies on clean background separation and contour detection, so it will not work on modern CAPTCHAs with noisy backgrounds, complex warping, or heavy character overlap.
- **Next Steps:**
  - Replace contour segmentation with an end-to-end **CRNN (Convolutional Recurrent Neural Network) using CTC Loss** so the model can read variable-length or overlapping text without manual bounding boxes.
  - Benchmark lightweight backbones like **MobileNetV3** or **ResNet50** against the custom CNN.

---

## 🙏 Acknowledgments

- Based on the methodology outlined in [How to break a CAPTCHA system in 15 minutes with Machine Learning](https://medium.com) by Adam Geitgey.
