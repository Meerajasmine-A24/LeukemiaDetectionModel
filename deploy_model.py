import tensorflow as tf
import numpy as np
from tensorflow.keras.preprocessing.image import ImageDataGenerator

# Load your saved model
model = tf.keras.models.load_model(r"C:\Users\meera\Desktop\Lukemia Project\leukemia_cnn_model.h5")

# Define class labels based on your training
class_labels = ['ALL', 'AML', 'CLL', 'CML', 'Healthy']  # <-- Replace with your real class names

# Create a test data generator
test_datagen = ImageDataGenerator(rescale=1./255)

# Load all test images
test_generator = test_datagen.flow_from_directory(
    r"C:\Users\meera\Desktop\Lukemia Project\Lukemia Data Set\test",
    target_size=(224, 224),
    batch_size=1,
    class_mode='categorical',
    shuffle=False  # Do not shuffle to maintain order
)

# Predict all images
predictions = model.predict(test_generator, verbose=1)
predicted_classes = np.argmax(predictions, axis=1)

# Print results
for i, pred_class_index in enumerate(predicted_classes):
    filename = test_generator.filenames[i]
    class_name = class_labels[pred_class_index]
    print(f"Image: {filename} --> Predicted Class: {class_name}")
