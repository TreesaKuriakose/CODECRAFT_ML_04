import os
import cv2
import numpy as np
from sklearn.model_selection import train_test_split
from tensorflow.keras.utils import to_categorical
from model import build_model


DATASET_PATH = "dataset/leapGestRecog"


IMG_SIZE = 64
NUM_CLASSES = 10

X = []
y = []


for subject in os.listdir(DATASET_PATH):
    subject_path = os.path.join(DATASET_PATH, subject)

    if not os.path.isdir(subject_path):
        continue

    for gesture in os.listdir(subject_path):
        gesture_path = os.path.join(subject_path, gesture)

        if not os.path.isdir(gesture_path):
            continue

        label = int(gesture.split('_')[0]) - 1


        for img_name in os.listdir(gesture_path):
            img_path = os.path.join(gesture_path, img_name)

            img = cv2.imread(img_path, cv2.IMREAD_GRAYSCALE)
            img = cv2.resize(img, (IMG_SIZE, IMG_SIZE))

            X.append(img)
            y.append(label)


X = np.array(X, dtype="float32") / 255.0
X = X.reshape(-1, IMG_SIZE, IMG_SIZE, 1)
y = np.array(y)


y = to_categorical(y, NUM_CLASSES)


X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, random_state=42, stratify=y
)


model = build_model(
    input_shape=(IMG_SIZE, IMG_SIZE, 1),
    num_classes=NUM_CLASSES
)


history = model.fit(
    X_train,
    y_train,
    validation_data=(X_test, y_test),
    epochs=15,
    batch_size=32
)


model.save("hand_gesture_model.h5")

print(" Model training complete and saved as hand_gesture_model.h5")
