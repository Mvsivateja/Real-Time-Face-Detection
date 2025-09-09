# Real-Time Face and Object Detection Using Python and OpenCV

Computer vision is a fascinating field that allows computers to understand and interpret the visual world. With advancements in **machine learning** and **deep learning**, it is now possible to perform tasks like **face detection**, **object detection**, and **real-time video analysis** with high accuracy. In this project, we will build a **real-time face and object detection system** using Python and OpenCV.

---

## 📌 Project Overview

This project demonstrates two major components:

1. **Face Detection** using Haar Cascade Classifiers (traditional machine learning technique).
2. **Object Detection** using a pre-trained deep learning model (MobileNet SSD).

Both will be integrated into a Python script that works in **real-time** using your webcam.

---

## 🧰 Prerequisites

Before starting, ensure that you have the following installed and downloaded.

### 1. Install Required Packages

```bash
pip install opencv-python numpy
```

### 2. Download Pre-trained Models

For object detection, download the following files and place them in your working directory:

* **`MobileNetSSD_deploy.prototxt`** → Defines the network architecture.
* **`MobileNetSSD_deploy.caffemodel`** → Contains the trained weights of the MobileNet SSD model.

You can find these files in OpenCV’s GitHub repository or various online sources.

---

## 👦 Face Detection (Haar Cascade)

We will use the **Haar Cascade Classifier** that comes bundled with OpenCV. It is trained to detect human faces.

### Code Example:

```python
import cv2

# Load Haar Cascade face detector
face_cascade = cv2.CascadeClassifier(cv2.data.haarcascades + 'haarcascade_frontalface_default.xml')

# Start webcam
cap = cv2.VideoCapture(0)

while True:
    ret, frame = cap.read()
    if not ret:
        break

    # Convert to grayscale
    gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
    
    # Detect faces
    faces = face_cascade.detectMultiScale(gray, scaleFactor=1.1, minNeighbors=5)

    # Draw bounding boxes
    for (x, y, w, h) in faces:
        cv2.rectangle(frame, (x, y), (x + w, y + h), (255, 0, 0), 2)

    cv2.imshow('Face Detection', frame)
    if cv2.waitKey(1) & 0xFF == ord('q'):
        break

cap.release()
cv2.destroyAllWindows()
```

📷 **Example Output:** A blue rectangle will appear around detected faces in the webcam feed.

---

## 📦 Object Detection (MobileNet SSD)

For object detection, we will use the **MobileNet-SSD (Single Shot Detector)**, a deep learning model trained on the COCO dataset.

### Supported Object Classes:

* Person
* Car, Bus, Bicycle, Motorbike
* Dog, Cat, Bird
* Airplane, Train, Boat
* Bottle, Chair, TV, etc.

### Code Example:

```python
import cv2
import numpy as np

# Load model
net = cv2.dnn.readNetFromCaffe("MobileNetSSD_deploy.prototxt", "MobileNetSSD_deploy.caffemodel")

# Define object classes
CLASSES = ["background", "aeroplane", "bicycle", "bird", "boat",
           "bottle", "bus", "car", "cat", "chair", "cow", "diningtable",
           "dog", "horse", "motorbike", "person", "pottedplant",
           "sheep", "sofa", "train", "tvmonitor"]

# Start webcam
cap = cv2.VideoCapture(0)

while True:
    ret, frame = cap.read()
    if not ret:
        break

    (h, w) = frame.shape[:2]
    blob = cv2.dnn.blobFromImage(cv2.resize(frame, (300, 300)), 0.007843, (300, 300), 127.5)

    net.setInput(blob)
    detections = net.forward()

    # Loop through detections
    for i in range(detections.shape[2]):
        confidence = detections[0, 0, i, 2]
        if confidence > 0.2:  # Filter weak detections
            idx = int(detections[0, 0, i, 1])
            box = detections[0, 0, i, 3:7] * np.array([w, h, w, h])
            (startX, startY, endX, endY) = box.astype("int")

            label = f"{CLASSES[idx]}: {confidence * 100:.2f}%"
            cv2.rectangle(frame, (startX, startY), (endX, endY), (0, 255, 0), 2)
            cv2.putText(frame, label, (startX, startY - 15), cv2.FONT_HERSHEY_SIMPLEX, 0.5, (0, 255, 0), 2)

    cv2.imshow("Object Detection", frame)
    if cv2.waitKey(1) & 0xFF == ord('q'):
        break

cap.release()
cv2.destroyAllWindows()
```

📷 **Example Output:** A green box with labels like "Person: 97%" around detected objects.

---

## 🚀 How to Run the Project

1. Save both scripts (`face_detection.py` and `object_detection.py`) in your project folder.
2. Ensure you have **OpenCV** installed (`pip install opencv-python`).
3. Place the `.caffemodel` and `.prototxt` files in the same folder for object detection.
4. Run the script in terminal:

   ```bash
   python face_detection.py
   ```

   or

   ```bash
   python object_detection.py
   ```
5. Press **q** to close the webcam window.

---

## 📊 Applications

* **Face Detection:** Security systems, attendance tracking, video conferencing apps.
* **Object Detection:** Traffic monitoring, autonomous vehicles, retail analytics, animal detection.

---

## ✅ Summary

* We implemented **Face Detection** using Haar Cascades.
* We extended the project to **Object Detection** using MobileNet SSD.
* Both work in **real-time** with a webcam.

This project is an excellent starting point for beginners in **Computer Vision** and can be extended into advanced projects like **Face Recognition**, **Emotion Detection**, or **Smart Surveillance Systems**.
