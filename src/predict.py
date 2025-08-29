import tensorflow as tf
import numpy as np
import cv2

# Load model
model = tf.keras.models.load_model("../models/gesture_cnn.h5")

# Class labels (update according to dataset)
class_names = ["Palm", "L", "Fist", "Fist_moved", "Thumb", 
               "Index", "Ok", "Palm_moved", "C", "Down"]

# Load test image
img = cv2.imread("../data/leapGestRecog/01_palm/frame_00_01_0001.png", cv2.IMREAD_GRAYSCALE)
img = cv2.resize(img, (128,128))
img = img.reshape(1,128,128,1) / 255.0

prediction = model.predict(img)
print("Predicted Gesture:", class_names[np.argmax(prediction)])
