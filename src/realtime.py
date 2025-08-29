import cv2
import numpy as np
import tensorflow as tf
import pyttsx3

# Load model
model = tf.keras.models.load_model("models/gesture_cnn.h5")

# Gesture labels (must match dataset folder names order)
class_names = ["Palm", "L", "Fist", "Fist_moved", "Thumb", 
               "Index", "Ok", "Palm_moved", "C", "Down", "Other"]

IMG_SIZE = 128

# Speech
engine = pyttsx3.init()
engine.setProperty('rate', 150)
engine.setProperty('volume', 1.0)

def speak(text):
    engine.say(text)
    engine.runAndWait()

# Webcam
cap = cv2.VideoCapture(0)
last_label = None

while True:
    ret, frame = cap.read()
    if not ret:
        break

    # ROI box
    x1, y1, x2, y2 = 100, 100, 400, 400
    roi = frame[y1:y2, x1:x2]

    # Preprocess
    gray = cv2.cvtColor(roi, cv2.COLOR_BGR2GRAY)
    gray = cv2.GaussianBlur(gray, (5,5), 0)
    resized = cv2.resize(gray, (IMG_SIZE, IMG_SIZE))
    reshaped = resized.reshape(1, IMG_SIZE, IMG_SIZE, 1) / 255.0

    # Prediction
    pred = model.predict(reshaped, verbose=0)
    label = class_names[np.argmax(pred)]

    # Show
    cv2.rectangle(frame, (x1,y1), (x2,y2), (0,255,0), 2)
    cv2.putText(frame, f"Gesture: {label}", (20,80),
                cv2.FONT_HERSHEY_SIMPLEX, 1, (0,255,0), 2)
    cv2.imshow("Gesture Recognition", frame)

    # Speak on change
    if last_label != label:
        print("Recognized:", label)
        speak(f"The gesture is {label}")
        last_label = label

    if cv2.waitKey(1) & 0xFF == ord('q'):
        break

cap.release()
cv2.destroyAllWindows()
