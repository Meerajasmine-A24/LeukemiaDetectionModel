import tkinter as tk
from tkinter import filedialog, Label, Button
from PIL import Image, ImageTk
import tensorflow as tf
import numpy as np

# Load your trained model
model = tf.keras.models.load_model(r"C:\Users\meera\Desktop\Lukemia Project\leukemia_cnn_model.h5")

# Define class labels exactly as your train_generator.class_indices
class_labels = ['ALL', 'AML', 'CLL', 'CML', 'Healthy']  # Replace with your real class names

def preprocess_image(image_path):
    img = tf.keras.preprocessing.image.load_img(image_path, target_size=(224, 224))
    img_array = tf.keras.preprocessing.image.img_to_array(img)
    img_array = img_array / 255.0  # Rescale like during training
    img_array = np.expand_dims(img_array, axis=0)  # Add batch dimension
    return img_array

def predict_image(image_path):
    processed_img = preprocess_image(image_path)
    prediction = model.predict(processed_img)
    predicted_class = class_labels[np.argmax(prediction)]
    confidence = np.max(prediction)
    return predicted_class, confidence

def upload_and_classify():
    file_path = filedialog.askopenfilename()
    if file_path:
        img = Image.open(file_path)
        img.thumbnail((300, 300))
        img = ImageTk.PhotoImage(img)
        panel.config(image=img)
        panel.image = img
        
        predicted_class, confidence = predict_image(file_path)
        result_label.config(text=f"Prediction: {predicted_class} ({confidence*100:.2f}% confidence)")

# Build UI
root = tk.Tk()
root.title("Leukemia Detector")

upload_button = Button(root, text="Upload Test Image", command=upload_and_classify)
upload_button.pack(pady=10)

panel = Label(root)
panel.pack(pady=10)

result_label = Label(root, text="Prediction Result", font=("Helvetica", 16))
result_label.pack(pady=10)

root.mainloop()
