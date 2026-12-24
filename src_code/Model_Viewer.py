import cv2
import gradio as gr
import imutils
from keras.models import load_model
import numpy as np
import pickle

MODEL_FILENAME = "captcha_model.hdf5"
MODEL_LABELS_FILENAME = "model_labels.dat"

# Load the model labels and trained neural network once at startup
with open(MODEL_LABELS_FILENAME, "rb") as f:
    lb = pickle.load(f)
model = load_model(MODEL_FILENAME)


def resize_to_fit(image, width, height):
    (h, w) = image.shape[:2]
    if w > h:
        image = imutils.resize(image, width=width)
    else:
        image = imutils.resize(image, height=height)
    padW = int((width - image.shape[1]) / 2.0)
    padH = int((height - image.shape[0]) / 2.0)
    image = cv2.copyMakeBorder(
        image, padH, padH, padW, padW, cv2.BORDER_REPLICATE
    )
    image = cv2.resize(image, (width, height))
    return image


def solve_captcha(input_image):
    if input_image is None:
        return None, "Please upload or drop a CAPTCHA image."

    # Gradio passes images as RGB NumPy arrays; convert to grayscale
    if len(input_image.shape) == 3:
        gray = cv2.cvtColor(input_image, cv2.COLOR_RGB2GRAY)
    else:
        gray = input_image.copy()
    padded = cv2.copyMakeBorder(gray, 20, 20, 20, 20, cv2.BORDER_REPLICATE)
    thresh = cv2.threshold(
        padded, 0, 255, cv2.THRESH_BINARY_INV | cv2.THRESH_OTSU
    )[1]
    contours = cv2.findContours(
        thresh.copy(), cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE
    )
    contours = imutils.grab_contours(contours)

    letter_image_regions = []

    # Loop through contours and extract letter regions
    for contour in contours:
        (x, y, w, h) = cv2.boundingRect(contour)
        if w / h > 1.25:
            half_width = int(w / 2)
            letter_image_regions.append((x, y, half_width, h))
            letter_image_regions.append((x + half_width, y, half_width, h))
        else:
            letter_image_regions.append((x, y, w, h))

    # Sort detected letters from left to right
    letter_image_regions = sorted(letter_image_regions, key=lambda x: x[0])

    # Create a 3-channel RGB output image for drawing green bounding boxes
    output = cv2.merge([padded, padded, padded])
    predictions = []
    if len(letter_image_regions) != 4:
        return (
            output,
            f"Segmentation warning: Found {len(letter_image_regions)} regions instead of 4.",
        )

    # Loop over each bounding box and predict the letter
    for letter_bounding_box in letter_image_regions:
        x, y, w, h = letter_bounding_box
        y1 = max(0, y - 2)
        y2 = min(padded.shape[0], y + h + 2)
        x1 = max(0, x - 2)
        x2 = min(padded.shape[1], x + w + 2)
        letter_image = padded[y1:y2, x1:x2]
        letter_image = resize_to_fit(letter_image, 20, 20)

        letter_image = np.expand_dims(letter_image, axis=2)
        letter_image = np.expand_dims(letter_image, axis=0)
        prediction = model.predict(letter_image, verbose=0)
        letter = lb.inverse_transform(prediction)[0]
        predictions.append(letter)

        cv2.rectangle(
            output, (x - 2, y - 2), (x + w + 4, y + h + 4), (0, 255, 0), 1
        )
        cv2.putText(
            output,
            letter,
            (x - 5, y - 5),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.55,
            (0, 255, 0),
            2,
        )

    captcha_text = "".join(predictions)
    return output, captcha_text


# Build the Gradio interface
demo = gr.Interface(
    fn=solve_captcha,
    inputs=gr.Image(type="numpy", label="Drag & Drop CAPTCHA Image"),
    outputs=[
        gr.Image(type="numpy", label="Segmented & Annotated CAPTCHA"),
        gr.Textbox(label="Predicted CAPTCHA Text"),
    ],
    title="CAPTCHA Solver",
    description="Upload or drag-and-drop a 4-character CAPTCHA image to segment the characters and predict the text.",
)


demo.launch()
