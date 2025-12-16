import cv2
import numpy as np
from tensorflow.keras.models import load_model
import os


model = load_model("hand_gesture_model.h5")
print(" Model loaded successfully")


gesture_labels = {
    0: "Palm",
    1: "L",
    2: "Fist",
    3: "Fist Moved",
    4: "Thumb",
    5: "Index",
    6: "OK",
    7: "Palm Moved",
    8: "C",
    9: "Down"
}


test_folder = "dataset/leapGestRecog/00/01_palm"


image_files = os.listdir(test_folder)
img_path = os.path.join(test_folder, image_files[0])

print("Using image:", img_path)


img = cv2.imread(img_path, cv2.IMREAD_GRAYSCALE)
img = cv2.resize(img, (64, 64))
img = img / 255.0
img = img.reshape(1, 64, 64, 1)


prediction = model.predict(img)
predicted_class = np.argmax(prediction)
confidence = np.max(prediction) * 100

print(" Predicted Gesture:", gesture_labels[predicted_class])
print(f" Confidence: {confidence:.2f}%")
