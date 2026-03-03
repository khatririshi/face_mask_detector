# Simple face detection only (without mask)

import cv2
import numpy as np

print("=" * 50)
print("SIMPLE FACE DETECTION")
print("=" * 50)

# Check if model exists
import os
if not os.path.exists("models/deploy.prototxt") or not os.path.exists("models/res10_300x300_ssd_iter_140000.caffemodel"):
    print("❌ Face detection models not found!")
    print("Please run: python download_models.py")
    exit()

print("📥 Loading face detection model...")
net = cv2.dnn.readNetFromCaffe(
    "models/deploy.prototxt",
    "models/res10_300x300_ssd_iter_140000.caffemodel"
)

print("📸 Opening webcam...")
cap = cv2.VideoCapture(0)

if not cap.isOpened():
    print("❌ Could not open webcam!")
    exit()

print("\n✅ READY! Green boxes will appear around faces")
print("Press 'q' to quit\n")

while True:
    # Read frame
    ret, frame = cap.read()
    if not ret:
        break
    
    # Get frame dimensions
    h, w = frame.shape[:2]
    
    # Prepare image for model
    blob = cv2.dnn.blobFromImage(cv2.resize(frame, (300, 300)), 1.0,
                                 (300, 300), (104.0, 177.0, 123.0))
    
    # Detect faces
    net.setInput(blob)
    detections = net.forward()
    
    # Draw boxes around faces
    for i in range(detections.shape[2]):
        confidence = detections[0, 0, i, 2]
        
        if confidence > 0.5:
            # Get face coordinates
            box = detections[0, 0, i, 3:7] * np.array([w, h, w, h])
            (x1, y1, x2, y2) = box.astype("int")
            
            # Draw green rectangle
            cv2.rectangle(frame, (x1, y1), (x2, y2), (0, 255, 0), 2)
            
            # Add confidence text
            text = f"Face: {confidence:.2f}"
            cv2.putText(frame, text, (x1, y1-10),
                       cv2.FONT_HERSHEY_SIMPLEX, 0.5, (0, 255, 0), 2)
    
    # Show count
    cv2.putText(frame, f"Faces detected: {i+1}", (10, 30),
               cv2.FONT_HERSHEY_SIMPLEX, 1, (0, 255, 0), 2)
    
    # Show frame
    cv2.imshow("Face Detection - Press 'q' to quit", frame)
    
    # Press 'q' to quit
    if cv2.waitKey(1) & 0xFF == ord('q'):
        break

cap.release()
cv2.destroyAllWindows()
print("\n✅ Done!")