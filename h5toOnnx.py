# In Python
import tensorflow as tf
import tf2onnx

model = tf.keras.models.load_model("leukemia_cnn_model.h5")
spec = (tf.TensorSpec((None, 224, 224, 3), tf.float32, name="input"),)
model_proto, _ = tf2onnx.convert.from_keras(model, input_signature=spec, output_path="leukemia_model.onnx")
