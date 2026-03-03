# face_mask_detector.py - Main class for face mask detection

import cv2
import numpy as np
import os
import time
from datetime import datetime
import random

class FaceMaskDetector:
    def __init__(self, face_prototxt, face_model, confidence_threshold=0.5):
        """
        Initialize the face detector
        """
        self.confidence_threshold = confidence_threshold
        
        # Load face detector model
        print("[INFO] Loading face detector model...")
        self.face_net = cv2.dnn.readNetFromCaffe(face_prototxt, face_model)
        
        # Colors for display
        self.colors = [(0, 0, 255), (0, 255, 0)]  # Red, Green
        self.labels = ['NO MASK', 'MASK']
        
        print("[INFO] Face detector loaded successfully!")
        
    def detect_faces(self, frame):
        """
        Detect faces in the frame
        """
        (h, w) = frame.shape[:2]
        
        # Create blob from image
        blob = cv2.dnn.blobFromImage(cv2.resize(frame, (300, 300)), 1.0,
                                     (300, 300), (104.0, 177.0, 123.0))
        
        # Pass blob through network
        self.face_net.setInput(blob)
        detections = self.face_net.forward()
        
        faces = []
        for i in range(detections.shape[2]):
            confidence = detections[0, 0, i, 2]
            
            if confidence > self.confidence_threshold:
                # Get bounding box coordinates
                box = detections[0, 0, i, 3:7] * np.array([w, h, w, h])
                (startX, startY, endX, endY) = box.astype("int")
                
                # Ensure bounding box is within frame
                startX = max(0, startX)
                startY = max(0, startY)
                endX = min(w, endX)
                endY = min(h, endY)
                
                faces.append({
                    'bbox': (startX, startY, endX, endY),
                    'confidence': confidence
                })
        
        return faces
    
    def simulate_mask_detection(self):
        """
        Simulate mask detection with random results
        (In real app, this would use a trained model)
        """
        class_id = random.randint(0, 1)
        confidence = random.uniform(0.6, 0.95)
        return class_id, confidence
    
    def process_frame(self, frame):
        """
        Process a single frame
        """
        output = frame.copy()
        
        # Detect faces
        faces = self.detect_faces(frame)
        
        # Process each face
        for face in faces:
            (startX, startY, endX, endY) = face['bbox']
            
            # Simulate mask detection
            class_id, confidence = self.simulate_mask_detection()
            
            # Get color and label
            color = self.colors[class_id]
            label = f"{self.labels[class_id]}: {confidence:.2f}"
            
            # Draw rectangle
            cv2.rectangle(output, (startX, startY), (endX, endY), color, 2)
            
            # Draw label background
            (label_w, label_h), _ = cv2.getTextSize(label, cv2.FONT_HERSHEY_SIMPLEX, 0.5, 2)
            cv2.rectangle(output, (startX, startY - label_h - 10), 
                         (startX + label_w, startY), color, -1)
            
            # Draw label text
            cv2.putText(output, label, (startX, startY - 5),
                       cv2.FONT_HERSHEY_SIMPLEX, 0.5, (255, 255, 255), 2)
        
        return output, len(faces)
    
    def run_webcam(self):
        """
        Run webcam detection
        """
        print("\n📸 Starting webcam...")
        cap = cv2.VideoCapture(0)
        
        if not cap.isOpened():
            print("❌ Could not open webcam!")
            print("\nTroubleshooting:")
            print("1. Check if camera is connected")
            print("2. Close other apps using camera")
            print("3. Try running as administrator")
            return
        
        print("✅ Webcam opened!")
        print("\n🎯 Controls: Press 'q' to quit, 's' to save")
        print("⚠️  DEMO MODE: Mask results are random\n")
        
        while True:
            ret, frame = cap.read()
            if not ret:
                print("❌ Failed to read from webcam")
                break
            
            # Process frame
            output, num_faces = self.process_frame(frame)
            
            # Add info text
            cv2.putText(output, "FACE MASK DETECTION - DEMO", (10, 30),
                       cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0, 255, 255), 2)
            cv2.putText(output, f"Faces: {num_faces}", (10, 60),
                       cv2.FONT_HERSHEY_SIMPLEX, 0.7, (255, 255, 255), 2)
            cv2.putText(output, "Press 'q' to quit, 's' to save", (10, 90),
                       cv2.FONT_HERSHEY_SIMPLEX, 0.6, (255, 255, 255), 2)
            
            # Show frame
            cv2.imshow("Face Mask Detection", output)
            
            # Handle key presses
            key = cv2.waitKey(1) & 0xFF
            if key == ord('q'):
                break
            elif key == ord('s'):
                filename = f"captured_{datetime.now().strftime('%Y%m%d_%H%M%S')}.jpg"
                cv2.imwrite(filename, output)
                print(f"📸 Saved: {filename}")
        
        cap.release()
        cv2.destroyAllWindows()
        print("\n✅ Program ended successfully!")

# If run directly
if __name__ == "__main__":
    print("=" * 60)
    print("FACE MASK DETECTOR - MAIN CLASS")
    print("=" * 60)
    print("\nThis is the main class file.")
    print("To run the detector, use run_face_detection.py")