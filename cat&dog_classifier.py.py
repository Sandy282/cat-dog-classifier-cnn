import tkinter as tk
from tkinter import filedialog
from PIL import Image, ImageTk
import numpy as np
from tensorflow.keras.applications.mobilenet_v2 import (
    MobileNetV2,
    preprocess_input,
    decode_predictions
)

# Load model
model = MobileNetV2(weights="imagenet")

# GUI window
root = tk.Tk()
root.title("Animal Classifier")
root.geometry("500x520")

label_img = tk.Label(root)
label_img.pack(pady=10)

result_label = tk.Label(root, text="", font=("Arial", 16))
result_label.pack(pady=10)

def classify_image():
    file_path = filedialog.askopenfilename(
        filetypes=[("Image Files", "*.jpg *.png *.jpeg")]
    )
    if not file_path:
        return

    img = Image.open(file_path).convert("RGB")
    img = img.resize((224, 224))

    img_array = np.array(img)
    img_array = np.expand_dims(img_array, axis=0)
    img_array = preprocess_input(img_array)

    preds = model.predict(img_array)
    decoded = decode_predictions(preds, top=1)[0][0]

    label = decoded[1].lower()

    dog_words = [
        "retriever", "shepherd", "husky", "pug",
        "terrier", "beagle", "rottweiler",
        "doberman", "chihuahua", "hound", "collie"
    ]

    cat_words = [
        "cat", "kitten", "tabby", "persian",
        "siamese", "egyptian"
    ]

    if any(w in label for w in dog_words):
        result = "DOG 🐶"
    elif any(w in label for w in cat_words):
        result = "CAT 🐱"
    else:
        result = "OTHER ANIMAL 🦁"

    result_label.config(
        text=f"Prediction: {result}\nLabel: {decoded[1]}"
    )

    display_img = ImageTk.PhotoImage(img.resize((250, 250)))
    label_img.config(image=display_img)
    label_img.image = display_img

btn = tk.Button(
    root,
    text="Select Image",
    command=classify_image,
    font=("Arial", 14)
)
btn.pack(pady=20)

root.mainloop()
