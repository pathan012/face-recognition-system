import face_recognition
import cv2
import os
import numpy as np

dataset_path = "../dataset"  # dataset folder ka path

known_encodings = []
known_names = []

for file in os.listdir(dataset_path):
    if file.endswith((".jpg", ".jpeg", ".png")):
        img_path = os.path.join(dataset_path, file)
        img = face_recognition.load_image_file(img_path)
        encodings = face_recognition.face_encodings(img)
        if encodings:  # Only if face detected
            known_encodings.append(encodings[0])
            known_names.append(os.path.splitext(file)[0])
            
print("✅ Known faces loaded:", known_names)
