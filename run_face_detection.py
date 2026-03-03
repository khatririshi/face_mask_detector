# run_face_detection.py - Main program to run face mask detection

import cv2
import numpy as np
import os
import sys
from datetime import datetime  # IMPORTANT: This fixes the error!
import random

print("=" * 60)
print("          FACE MASK DETECTION SYSTEM")
print("=" * 60)

# Check current directory
current_dir = os.getcwd()
print(f"📁 Current folder: {current_dir}")

# Check if face detection models exist
print("\n🔍 Checking face detection models...")
if not os.path.exists("models/deploy.prototxt"):
    print("❌ Missing: models/deploy.prototxt")
    print("📥 Please run: python download_models.py")
    sys.exit(1)

if not os.path.exists("models/res10_300x300_ssd_iter_140000.caffemodel"):
    print("❌ Missing: models/res10_300x300_ssd_iter_140000.caffemodel")
    print("📥 Please run: python download_models.py")
    sys.exit(1)

print("✅ Face detection models found!")
print("\n⚠️  NOTE: Using demo mode (random mask results)")
print("   For real mask detection, you need trained models\n")

try:
    # Load face detection model
    print("📥 Loading face detection model...")
    face_net = cv2.dnn.readNetFromCaffe(
        "models/deploy.prototxt",
        "models/res10_300x300_ssd_iter_140000.caffemodel"
    )
    print("✅ Face detection model loaded!")
    
    # Start webcam
    print("\n📸 Opening webcam...")
    cap = cv2.VideoCapture(0)
    
    if not cap.isOpened():
        print("❌ Could not open webcam!")
        print("\nTroubleshooting:")
        print("1. Check if camera is connected")
        print("2. Close other apps using camera")
        print("3. Try running as administrator")
        sys.exit(1)
    
    print("✅ Webcam opened successfully!")
    print("\n🎯 Controls:")
    print("   Press 'q' - Quit")
    print("   Press 's' - Save current frame")
    print("-" * 60)
    
    # Colors for display
    colors = [(0, 0, 255), (0, 255, 0)]  # Red, Green
    labels = ['NO MASK', 'MASK']
    
    while True:
        # Read frame
        ret, frame = cap.read()
        if not ret:
            print("❌ Failed to read from webcam")
            break
        
        # Get frame dimensions
        h, w = frame.shape[:2]
        
        # Prepare image for face detection
        blob = cv2.dnn.blobFromImage(cv2.resize(frame, (300, 300)), 1.0,
                                     (300, 300), (104.0, 177.0, 123.0))
        
        # Detect faces
        face_net.setInput(blob)
        detections = face_net.forward()
        
        # Process each detection
        faces_count = 0
        for i in range(detections.shape[2]):
            confidence = detections[0, 0, i, 2]
            
            if confidence > 0.5:
                faces_count += 1
                
                # Get face coordinates
                box = detections[0, 0, i, 3:7] * np.array([w, h, w, h])
                (x1, y1, x2, y2) = box.astype("int")
                
                # Ensure coordinates are within frame
                x1 = max(0, x1)
                y1 = max(0, y1)
                x2 = min(w, x2)
                y2 = min(h, y2)
                
                # For demonstration, randomly decide mask or no mask
                mask_detected = random.randint(0, 1)
                mask_confidence = random.uniform(0.6, 0.95)
                
                # Set color and label
                color = colors[mask_detected]
                label = f"{labels[mask_detected]}: {mask_confidence:.2f}"
                
                # Draw rectangle
                cv2.rectangle(frame, (x1, y1), (x2, y2), color, 2)
                
                # Draw label background
                (label_w, label_h), _ = cv2.getTextSize(label, cv2.FONT_HERSHEY_SIMPLEX, 0.5, 2)
                cv2.rectangle(frame, (x1, y1 - label_h - 10), (x1 + label_w, y1), color, -1)
                
                # Draw label text
                cv2.putText(frame, label, (x1, y1 - 5),
                           cv2.FONT_HERSHEY_SIMPLEX, 0.5, (255, 255, 255), 2)
        
        # Add info text
        cv2.putText(frame, "FACE MASK DETECTION - DEMO", (10, 30),
                   cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0, 255, 255), 2)
        cv2.putText(frame, f"Faces: {faces_count}", (10, 60),
                   cv2.FONT_HERSHEY_SIMPLEX, 0.7, (255, 255, 255), 2)
        cv2.putText(frame, "Press 'q' to quit, 's' to save", (10, 90),
                   cv2.FONT_HERSHEY_SIMPLEX, 0.6, (255, 255, 255), 2)
        
        # Show frame
        cv2.imshow("Face Mask Detection", frame)
        
        # Handle key presses
        key = cv2.waitKey(1) & 0xFF
        if key == ord('q'):
            break
        elif key == ord('s'):
            # This line now works because we imported datetime at the top
            filename = f"captured_{datetime.now().strftime('%Y%m%d_%H%M%S')}.jpg"
            cv2.imwrite(filename, frame)
            print(f"📸 Saved: {filename}")
    
    # Clean up
    cap.release()
    cv2.destroyAllWindows()
    print("\n✅ Program ended successfully!")

except Exception as e:
    print(f"\n❌ Error: {str(e)}")
    print("\n🔧 Quick fixes:")
    print("   1. Make sure you ran: python download_models.py")
    print("   2. Check if files are in the 'models' folder")
    print("   3. Try running as administrator")

finally:
    print("\n" + "=" * 60)