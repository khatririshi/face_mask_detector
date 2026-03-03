# working_mask_detector.py - Simple working version

import cv2
import numpy as np
import os
import time
from datetime import datetime
import random

class SimpleMaskDetector:
    def __init__(self):
        """Initialize the detector"""
        # Colors for display
        self.colors = [(0, 0, 255), (0, 255, 0)]  # Red, Green
        self.labels = ['NO MASK', 'MASK']
        print("✅ Simple Mask Detector initialized")
        
    def detect_faces_haar(self, frame):
        """Simple face detection using Haar Cascade"""
        # Convert to grayscale
        gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
        
        # Load Haar cascade for face detection
        face_cascade = cv2.CascadeClassifier(cv2.data.haarcascades + 'haarcascade_frontalface_default.xml')
        
        # Detect faces
        faces = face_cascade.detectMultiScale(gray, 1.1, 4)
        
        return faces
    
    def run(self):
        """Run the detector"""
        print("\n📸 Starting webcam...")
        cap = cv2.VideoCapture(0)
        
        if not cap.isOpened():
            print("❌ Could not open webcam!")
            return
        
        print("✅ Webcam opened!")
        print("\n🎯 Controls: Press 'q' to quit, 's' to save")
        print("⚠️  Using simple Haar cascade for face detection")
        print("   Mask results are random (DEMO MODE)\n")
        
        while True:
            ret, frame = cap.read()
            if not ret:
                break
            
            # Detect faces using Haar cascade
            faces = self.detect_faces_haar(frame)
            
            # Process each face
            for (x, y, w, h) in faces:
                # Random mask detection
                mask_detected = random.randint(0, 1)
                confidence = random.uniform(0.6, 0.95)
                
                # Set color and label
                color = self.colors[mask_detected]
                label = f"{self.labels[mask_detected]}: {confidence:.2f}"
                
                # Draw rectangle
                cv2.rectangle(frame, (x, y), (x + w, y + h), color, 2)
                
                # Draw label background
                (label_w, label_h), _ = cv2.getTextSize(label, cv2.FONT_HERSHEY_SIMPLEX, 0.5, 2)
                cv2.rectangle(frame, (x, y - label_h - 10), (x + label_w, y), color, -1)
                
                # Draw label text
                cv2.putText(frame, label, (x, y - 5),
                           cv2.FONT_HERSHEY_SIMPLEX, 0.5, (255, 255, 255), 2)
            
            # Add info text
            cv2.putText(frame, f"Faces: {len(faces)}", (10, 30),
                       cv2.FONT_HERSHEY_SIMPLEX, 0.7, (255, 255, 255), 2)
            cv2.putText(frame, "DEMO MODE - Random Results", (10, 60),
                       cv2.FONT_HERSHEY_SIMPLEX, 0.6, (0, 255, 255), 2)
            cv2.putText(frame, "Press 'q' to quit, 's' to save", (10, 90),
                       cv2.FONT_HERSHEY_SIMPLEX, 0.6, (255, 255, 255), 2)
            
            # Show frame
            cv2.imshow("Face Mask Detection (Simple)", frame)
            
            # Handle keys
            key = cv2.waitKey(1) & 0xFF
            if key == ord('q'):
                break
            elif key == ord('s'):
                filename = f"captured_{datetime.now().strftime('%Y%m%d_%H%M%S')}.jpg"
                cv2.imwrite(filename, frame)
                print(f"📸 Saved: {filename}")
        
        cap.release()
        cv2.destroyAllWindows()
        print("\n✅ Done!")

# Run the detector
if __name__ == "__main__":
    print("=" * 60)
    print("SIMPLE FACE MASK DETECTOR")
    print("=" * 60)
    
    detector = SimpleMaskDetector()
    detector.run()